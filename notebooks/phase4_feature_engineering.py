"""
Phase 4 - Feature Engineering
Project: SEPHORA - Predict Your Next Moisturiser

Reads ONLY Phase 3 processed datasets:
  - dataset/processed/moisturisers.csv
  - dataset/processed/cleaned_reviews.csv
  - dataset/processed/cleaned_products.csv

Generates outputs in dataset/processed/features/:
  - product_features.csv
  - product_review_features.csv
  - ingredient_vocabulary.csv
  - (plus summary stats JSON in scratch/ or console for reporting)

Important Design Guarantees:
  1. Preserves product_id and author_id as string identifiers.
  2. Retains all 404 moisturiser products, including the 9 cold-start products.
  3. Separates intrinsic product features (product_features.csv) from review-derived
     summaries (product_review_features.csv) to prevent data leakage.
  4. Provides reusable compute_product_review_features(reviews_df, moist_df) so Phase 5
     can compute review features strictly on training folds without held-out test leakage.
  5. Preserves missing values without fabricating data or filling missing helpfulness/ratings with 0.
"""

import os
import re
import json
import math
from collections import Counter
import numpy as np
import pandas as pd

# ==============================================================================
# PATHS
# ==============================================================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
FEATURES_DIR = os.path.join(PROCESSED_DIR, "features")
os.makedirs(FEATURES_DIR, exist_ok=True)

MOISTURISERS_PATH = os.path.join(PROCESSED_DIR, "moisturisers.csv")
REVIEWS_PATH = os.path.join(PROCESSED_DIR, "cleaned_reviews.csv")
PRODUCTS_PATH = os.path.join(PROCESSED_DIR, "cleaned_products.csv")

# ==============================================================================
# LEXICON-BASED SENTIMENT SCORER (DETERMINISTIC, ZERO EXTERNAL DOWNLOADS)
# ==============================================================================
POS_WORDS = {
    "love", "loved", "loves", "loving", "great", "amazing", "awesome", "excellent",
    "best", "good", "nice", "perfect", "wonderful", "fantastic", "favorite", "favourite",
    "holy", "grail", "hydrate", "hydrated", "hydrating", "hydration", "moisturize",
    "moisturized", "moisturizing", "moisturizes", "soft", "softer", "softness", "smooth",
    "smoother", "smooths", "glow", "glowing", "glowy", "dewy", "plump", "plumping",
    "radiant", "gentle", "soothing", "soothes", "calm", "calming", "calms", "lightweight",
    "absorbs", "absorbed", "absorbing", "refreshing", "silky", "creamy", "rich",
    "nourishing", "nourishes", "clear", "cleared", "bright", "brighter", "brightening",
    "firm", "firmer", "recommend", "recommended", "recommends", "worth", "repurchase",
    "repurchased", "staple", "obsessed", "comfortable", "clean", "natural", "effective",
    "helped", "helps", "improved", "improves", "improvement", "impressed", "happy",
    "pleased", "satisfied", "miracle", "heavenly", "velvety", "supple", "balanced",
    "healthy", "flawless", "seamless", "non-greasy", "nongreasy", "light",
}

NEG_WORDS = {
    "hate", "hated", "hates", "bad", "worst", "terrible", "awful", "horrible",
    "disappointed", "disappointing", "disappointment", "waste", "useless", "broke",
    "breakout", "breakouts", "acne", "pimple", "pimples", "clog", "clogged", "clogs",
    "greasy", "oily", "sticky", "tacky", "heavy", "thick", "pill", "pills", "pilling",
    "dry", "dried", "dries", "drying", "flaky", "flaking", "irritate", "irritated",
    "irritates", "irritating", "irritation", "burn", "burned", "burning", "burns",
    "sting", "stings", "stinging", "rash", "redness", "itchy", "itch", "allergic",
    "reaction", "sensitive", "smell", "smells", "smelled", "scent", "fragrance",
    "perfume", "stink", "stinks", "awful", "overpriced", "expensive", "return",
    "returned", "returning", "refund", "meh", "mediocre", "underwhelming", "poor",
    "cheap", "tiny", "less", "nothing", "nope", "avoid", "regret", "uncomfortable",
    "suffocating", "shiny", "shine", "dull", "rough", "tight", "rash", "hive", "hives",
    "welts", "swollen", "migraine", "headache", "unusable", "terribly",
}

NEGATIONS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely", "scarcely",
    "without", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
    "isn't", "isnt", "wasn't", "wasnt", "weren't", "werent", "won't", "wont",
    "can't", "cant", "couldn't", "couldnt", "wouldn't", "wouldnt", "shouldn't",
}


def score_review_sentiment(text):
    """
    Deterministic lexicon + negation-window sentiment score in [-1.0, 1.0].
    Preserves NaN if text is missing.
    """
    if pd.isna(text):
        return np.nan
    s = str(text).strip()
    if not s:
        return np.nan
    tokens = s.split()
    pos_hits = 0.0
    neg_hits = 0.0
    n = len(tokens)
    for i, tok in enumerate(tokens):
        # Check 2-token backward negation window
        negated = any(tokens[j] in NEGATIONS for j in range(max(0, i - 2), i))
        if tok in POS_WORDS:
            if negated:
                neg_hits += 1.0
            else:
                pos_hits += 1.0
        elif tok in NEG_WORDS:
            if negated:
                pos_hits += 0.5  # "not greasy" / "not irritating" is mildly positive
            else:
                neg_hits += 1.0
    total = pos_hits + neg_hits
    if total == 0:
        return 0.0
    return round((pos_hits - neg_hits) / total, 4)


def parse_size_ml(size_str):
    """Extract approximate product volume in mL (or g as 1:1 proxy) from size string; NaN if unavailable."""
    if pd.isna(size_str):
        return np.nan
    s = str(size_str).lower()
    # Prefer explicit mL or g values
    m_ml = re.search(r"(\d*\.?\d+)\s*(?:ml|g)\b", s)
    if m_ml:
        return float(m_ml.group(1))
    # Fall back to fl oz -> mL
    m_oz = re.search(r"(\d*\.?\d+)\s*oz\b", s)
    if m_oz:
        return round(float(m_oz.group(1)) * 29.5735, 2)
    return np.nan


def to_tfidf_token(ing):
    """Convert normalized ingredient name into a single space-safe token for TF-IDF."""
    tok = re.sub(r"[^a-z0-9]+", "_", ing.lower()).strip("_")
    return tok


def build_ingredient_vocabulary(moist_df):
    """Build ingredient vocabulary table across the moisturisers with non-null ingredients."""
    valid_ings = moist_df["ingredients_normalized"].dropna()
    n_docs = len(valid_ings)
    df_counter = Counter()
    for val in valid_ings:
        tokens = [t.strip() for t in str(val).split("|") if t.strip()]
        for t in set(tokens):
            df_counter[t] += 1

    rows = []
    for idx, (ing, cnt) in enumerate(sorted(df_counter.items(), key=lambda x: (-x[1], x[0])), start=1):
        idf = math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0
        rows.append({
            "ingredient_id": f"ING_{idx:04d}",
            "ingredient_name": ing,
            "tfidf_token": to_tfidf_token(ing),
            "product_count": int(cnt),
            "product_share_pct": round(cnt / n_docs * 100.0, 2),
            "idf_weight": round(idf, 4),
            "in_top_30": int(idx <= 30),
        })
    vocab_df = pd.DataFrame(rows)
    return vocab_df


def safe_zscore(series):
    """Standardize non-null values; preserve NaN."""
    valid = series.dropna()
    if len(valid) <= 1 or valid.std(ddof=0) == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return ((series - valid.mean()) / valid.std(ddof=0)).round(4)


def safe_minmax(series):
    """Min-max scale non-null values to [0, 1]; preserve NaN."""
    valid = series.dropna()
    if len(valid) <= 1 or valid.max() == valid.min():
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return ((series - valid.min()) / (valid.max() - valid.min())).round(4)


def build_product_features(moist_df, cleaned_products_df, vocab_df):
    """
    Construct product_features.csv strictly from intrinsic product attributes.
    Does NOT include review ratings, review counts, or loves_count to avoid leakage.
    """
    pf = pd.DataFrame()
    pf["product_id"] = moist_df["product_id"].astype("string")
    pf["product_name"] = moist_df["product_name"].astype("string")
    pf["brand_id"] = moist_df["brand_id"].astype("string")
    pf["brand_name"] = moist_df["brand_name"].astype("string")
    pf["primary_category"] = moist_df["primary_category"].astype("string")
    pf["secondary_category"] = moist_df["secondary_category"].astype("string")
    pf["tertiary_category"] = moist_df["tertiary_category"].astype("string")
    pf["is_night_cream"] = (moist_df["tertiary_category"] == "Night Creams").astype("Int64")

    # Merchandising / availability flags
    for col in ["limited_edition", "new", "online_only", "out_of_stock", "sephora_exclusive", "child_count"]:
        pf[col] = moist_df[col].astype("Int64")

    # Price & size numerical features
    pf["price_usd"] = moist_df["price_usd"].astype("float64")
    pf["price_inr"] = moist_df["price_inr"].astype("float64")
    pf["log_price_usd"] = np.log1p(pf["price_usd"]).round(4)
    pf["price_usd_zscore"] = safe_zscore(pf["price_usd"])
    pf["price_usd_minmax"] = safe_minmax(pf["price_usd"])
    pf["price_percentile_in_moisturisers"] = (pf["price_usd"].rank(pct=True) * 100.0).round(2)

    # Price percentile within all Skincare products from cleaned_products.csv (catalog context only)
    skincare_prices = cleaned_products_df.loc[
        cleaned_products_df["primary_category"] == "Skincare", "price_usd"
    ].dropna().values
    skincare_sorted = np.sort(skincare_prices)
    pf["price_percentile_in_skincare"] = [
        round(float(np.searchsorted(skincare_sorted, p, side="right")) / len(skincare_sorted) * 100.0, 2)
        for p in pf["price_usd"]
    ]

    # Price tier based on moisturiser quartiles ($39, $59, $85)
    pf["price_tier"] = pd.cut(
        pf["price_usd"],
        bins=[0, 39.0, 59.0, 85.0, float("inf")],
        labels=["Budget (<= $39)", "Mid-Range ($39-$59)", "Premium ($59-$85)", "Luxury (> $85)"],
        include_lowest=True,
    ).astype("string")

    pf["size_ml_approx"] = moist_df["size"].map(parse_size_ml).astype("float64")
    pf["price_per_ml_usd"] = (pf["price_usd"] / pf["size_ml_approx"]).round(4)
    pf["price_per_ml_inr"] = (pf["price_inr"] / pf["size_ml_approx"]).round(2)
    pf["has_sale_price"] = moist_df["sale_price_usd"].notna().astype("Int64")
    pf["has_value_price"] = moist_df["value_price_usd"].notna().astype("Int64")

    # Ingredient features (preserve missingness when ingredients_normalized is NaN)
    has_ing = moist_df["ingredients_normalized"].notna()
    pf["has_ingredients"] = has_ing.astype("Int64")
    pf["ingredient_count"] = moist_df["ingredient_count"].where(has_ing, np.nan).astype("Int64")
    pf["ingredient_count_zscore"] = safe_zscore(pf["ingredient_count"].astype("float64"))
    pf["ingredients_normalized"] = moist_df["ingredients_normalized"].astype("string")

    # Space-separated atomic tokens for TF-IDF
    ing_token_sets = []
    ing_tfidf_strs = []
    for val in moist_df["ingredients_normalized"]:
        if pd.isna(val):
            ing_token_sets.append(None)
            ing_tfidf_strs.append(np.nan)
        else:
            toks = [t.strip() for t in str(val).split("|") if t.strip()]
            ing_token_sets.append(set(toks))
            ing_tfidf_strs.append(" ".join(to_tfidf_token(t) for t in toks))
    pf["ingredients_text_for_tfidf"] = pd.Series(ing_tfidf_strs, dtype="string")

    # Top 25 frequent ingredients binary indicators (NaN if product lacks ingredients)
    top25_ings = vocab_df.head(25)["ingredient_name"].tolist()
    for ing_name in top25_ings:
        col_name = "ing_" + to_tfidf_token(ing_name)[:40]
        vals = []
        for tset in ing_token_sets:
            if tset is None:
                vals.append(pd.NA)
            else:
                vals.append(1 if ing_name in tset else 0)
        pf[col_name] = pd.Series(vals, dtype="Int64")

    # Key skincare active / formulation family indicators derived strictly from ingredients
    active_patterns = {
        "ing_family_hyaluronic": r"hyaluron",
        "ing_family_niacinamide": r"\bniacinamide\b",
        "ing_family_ceramide": r"ceramide",
        "ing_family_squalane": r"\bsqualane\b|\bsqualene\b",
        "ing_family_peptides": r"peptide",
        "ing_family_vitamin_c": r"ascorb",
        "ing_family_aha_bha": r"glycolic acid|lactic acid|salicylic acid|mandelic acid",
        "ing_family_retinoid": r"\bretinol\b|\bretinal\b|\bretinyl|\bbakuchiol\b",
        "ing_family_fragrance_parfum": r"parfum|fragrance",
        "ing_family_silicones": r"dimethicone|cyclopentasiloxane|cyclohexasiloxane|amodimethicone",
    }
    for col_name, pat in active_patterns.items():
        rx = re.compile(pat)
        vals = []
        for tset in ing_token_sets:
            if tset is None:
                vals.append(pd.NA)
            else:
                vals.append(1 if any(rx.search(t) for t in tset) else 0)
        pf[col_name] = pd.Series(vals, dtype="Int64")

    # Highlights & explicit skin suitability features
    has_hl = moist_df["highlights_clean"].notna()
    pf["has_highlights"] = has_hl.astype("Int64")
    pf["highlights_clean"] = moist_df["highlights_clean"].astype("string")
    pf["highlights_count"] = moist_df["highlights_count"].where(has_hl, np.nan).astype("Int64")

    hl_sets = []
    for val in moist_df["highlights_clean"]:
        if pd.isna(val):
            hl_sets.append(None)
        else:
            hl_sets.append({h.strip() for h in str(val).split("|") if h.strip()})

    # Explicit skin suitability ONLY from "Best for ... Skin" highlight tags
    suit_tags = {
        "Best for Dry Skin",
        "Best for Oily Skin",
        "Best for Combination Skin",
        "Best for Normal Skin",
        "Best for Dry, Combo, Normal Skin",
        "Best for Oily, Combo, Normal Skin",
    }
    has_suit = []
    suit_dry, suit_oily, suit_combo, suit_normal = [], [], [], []
    for hset in hl_sets:
        if hset is None:
            has_suit.append(0)
            suit_dry.append(pd.NA)
            suit_oily.append(pd.NA)
            suit_combo.append(pd.NA)
            suit_normal.append(pd.NA)
        else:
            present_tags = hset & suit_tags
            if not present_tags:
                has_suit.append(0)
                suit_dry.append(pd.NA)
                suit_oily.append(pd.NA)
                suit_combo.append(pd.NA)
                suit_normal.append(pd.NA)
            else:
                has_suit.append(1)
                suit_dry.append(1 if ("Best for Dry Skin" in present_tags or "Best for Dry, Combo, Normal Skin" in present_tags) else 0)
                suit_oily.append(1 if ("Best for Oily Skin" in present_tags or "Best for Oily, Combo, Normal Skin" in present_tags) else 0)
                suit_combo.append(1 if ("Best for Combination Skin" in present_tags or "Best for Dry, Combo, Normal Skin" in present_tags or "Best for Oily, Combo, Normal Skin" in present_tags) else 0)
                suit_normal.append(1 if ("Best for Normal Skin" in present_tags or "Best for Dry, Combo, Normal Skin" in present_tags or "Best for Oily, Combo, Normal Skin" in present_tags) else 0)

    pf["has_explicit_skin_suitability_tag"] = pd.Series(has_suit, dtype="Int64")
    pf["explicit_suitable_dry"] = pd.Series(suit_dry, dtype="Int64")
    pf["explicit_suitable_oily"] = pd.Series(suit_oily, dtype="Int64")
    pf["explicit_suitable_combination"] = pd.Series(suit_combo, dtype="Int64")
    pf["explicit_suitable_normal"] = pd.Series(suit_normal, dtype="Int64")

    # Key highlight benefit/claim indicators (NaN if highlights_clean is missing)
    highlight_flags = {
        "hl_good_for_dryness": ["Good for: Dryness"],
        "hl_good_for_anti_aging": ["Good for: Anti-Aging"],
        "hl_good_for_dullness": ["Good for: Dullness/Uneven Texture"],
        "hl_good_for_loss_of_firmness": ["Good for: Loss of firmness"],
        "hl_good_for_redness": ["Good for: Redness"],
        "hl_good_for_pores": ["Good for: Pores"],
        "hl_good_for_acne_blemishes": ["Good for: Acne/Blemishes"],
        "hl_good_for_dark_spots": ["Good for: Dark spots"],
        "hl_hydrating": ["Hydrating"],
        "hl_plumping": ["Plumping"],
        "hl_clean_at_sephora": ["Clean at Sephora"],
        "hl_vegan": ["Vegan"],
        "hl_cruelty_free": ["Cruelty-Free"],
        "hl_fragrance_free": ["Fragrance Free"],
        "hl_hypoallergenic": ["Hypoallergenic"],
        "hl_oil_free": ["Oil Free"],
        "hl_alcohol_free": ["Alcohol Free"],
        "hl_without_parabens": ["Without Parabens"],
        "hl_without_silicones": ["Without Silicones"],
        "hl_spf_or_uv": ["SPF", "UV Protection", "Reef Safe SPF"],
        "hl_hyaluronic_acid": ["Hyaluronic Acid"],
        "hl_niacinamide": ["Niacinamide"],
        "hl_vitamin_c": ["Vitamin C"],
        "hl_retinol": ["Retinol"],
        "hl_salicylic_acid": ["Salicylic Acid"],
        "hl_aha_glycolic_lactic": ["AHA/Glycolic Acid", "Lactic Acid"],
    }
    for col_name, target_tags in highlight_flags.items():
        tset_target = set(target_tags)
        vals = []
        for hset in hl_sets:
            if hset is None:
                vals.append(pd.NA)
            else:
                vals.append(1 if (hset & tset_target) else 0)
        pf[col_name] = pd.Series(vals, dtype="Int64")

    # Content-based model text feature (purely product metadata + highlights + ingredients)
    content_texts = []
    for idx in range(len(pf)):
        parts = [
            str(pf.loc[idx, "brand_name"]),
            str(pf.loc[idx, "product_name"]),
        ]
        if pd.notna(pf.loc[idx, "tertiary_category"]):
            parts.append(str(pf.loc[idx, "tertiary_category"]))
        if pd.notna(pf.loc[idx, "highlights_clean"]):
            parts.append(str(pf.loc[idx, "highlights_clean"]).replace(" | ", " "))
        if pd.notna(pf.loc[idx, "ingredients_text_for_tfidf"]):
            parts.append(str(pf.loc[idx, "ingredients_text_for_tfidf"]))
        content_texts.append(" ".join(parts).lower())
    pf["content_text"] = pd.Series(content_texts, dtype="string")

    return pf


def compute_product_review_features(reviews_df, moist_df):
    """
    Aggregate review-level and customer-reported skin-type features per product_id.
    Retains all products in moist_df (including cold-start products with 0 reviews).
    Designed so Phase 5 can call this function strictly on training-split reviews to avoid leakage.
    """
    rev = reviews_df.copy()
    rev["product_id"] = rev["product_id"].astype("string")
    rev["author_id"] = rev["author_id"].astype("string")
    rev["sentiment_score"] = rev["review_text_clean"].map(score_review_sentiment)

    # Base product list (all 404 moisturisers, preserving order and cold-start items)
    base = pd.DataFrame({"product_id": moist_df["product_id"].astype("string")})

    # Overall aggregates per product
    grouped = rev.groupby("product_id", sort=False)
    agg_rows = []
    for pid, grp in grouped:
        n_rev = len(grp)
        ratings = grp["rating"].dropna().astype("float64")
        rec_valid = grp["is_recommended"].dropna().astype("float64")
        sent_valid = grp["sentiment_score"].dropna()
        help_valid = grp["helpfulness"].dropna()
        wc_valid = grp["review_word_count"].dropna().astype("float64")

        row = {
            "product_id": pid,
            "has_reviews": 1,
            "review_count": int(n_rev),
            "unique_author_count": int(grp["author_id"].nunique()),
            "avg_review_rating": round(float(ratings.mean()), 4) if len(ratings) > 0 else np.nan,
            "median_review_rating": round(float(ratings.median()), 4) if len(ratings) > 0 else np.nan,
            "std_review_rating": round(float(ratings.std(ddof=1)), 4) if len(ratings) > 1 else np.nan,
            "pct_5_star_reviews": round(float((ratings == 5).mean() * 100.0), 2) if len(ratings) > 0 else np.nan,
            "pct_4_5_star_reviews": round(float((ratings >= 4).mean() * 100.0), 2) if len(ratings) > 0 else np.nan,
            "pct_1_2_star_reviews": round(float((ratings <= 2).mean() * 100.0), 2) if len(ratings) > 0 else np.nan,
            "recommendation_non_null_count": int(len(rec_valid)),
            "recommendation_pct": round(float(rec_valid.mean() * 100.0), 2) if len(rec_valid) > 0 else np.nan,
            "sentiment_non_null_count": int(len(sent_valid)),
            "avg_sentiment_score": round(float(sent_valid.mean()), 4) if len(sent_valid) > 0 else np.nan,
            "pct_positive_sentiment": round(float((sent_valid > 0).mean() * 100.0), 2) if len(sent_valid) > 0 else np.nan,
            "pct_negative_sentiment": round(float((sent_valid < 0).mean() * 100.0), 2) if len(sent_valid) > 0 else np.nan,
            "helpfulness_non_null_count": int(len(help_valid)),
            "avg_helpfulness": round(float(help_valid.mean()), 4) if len(help_valid) > 0 else np.nan,
            "avg_review_word_count": round(float(wc_valid.mean()), 2) if len(wc_valid) > 0 else np.nan,
            "cust_skin_missing_review_count": int(grp["skin_type"].isna().sum()),
        }

        # Customer-reported skin-type breakdown (clearly separated from product suitability)
        for st in ["dry", "oily", "combination", "normal"]:
            s_grp = grp[grp["skin_type"] == st]
            s_cnt = len(s_grp)
            row[f"cust_skin_{st}_review_count"] = int(s_cnt)
            row[f"cust_skin_{st}_share_pct"] = round(s_cnt / n_rev * 100.0, 2) if n_rev > 0 else np.nan
            if s_cnt > 0:
                s_rat = s_grp["rating"].dropna().astype("float64")
                s_rec = s_grp["is_recommended"].dropna().astype("float64")
                s_sent = s_grp["sentiment_score"].dropna()
                row[f"cust_skin_{st}_avg_rating"] = round(float(s_rat.mean()), 4) if len(s_rat) > 0 else np.nan
                row[f"cust_skin_{st}_rec_non_null_count"] = int(len(s_rec))
                row[f"cust_skin_{st}_rec_pct"] = round(float(s_rec.mean() * 100.0), 2) if len(s_rec) > 0 else np.nan
                row[f"cust_skin_{st}_avg_sentiment"] = round(float(s_sent.mean()), 4) if len(s_sent) > 0 else np.nan
            else:
                row[f"cust_skin_{st}_avg_rating"] = np.nan
                row[f"cust_skin_{st}_rec_non_null_count"] = 0
                row[f"cust_skin_{st}_rec_pct"] = np.nan
                row[f"cust_skin_{st}_avg_sentiment"] = np.nan

        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    prf = base.merge(agg_df, on="product_id", how="left")

    # Fill count/flag columns for cold-start products with 0, keep averages/percentages as NaN!
    zero_fill_cols = [
        "has_reviews", "review_count", "unique_author_count",
        "recommendation_non_null_count", "sentiment_non_null_count",
        "helpfulness_non_null_count", "cust_skin_missing_review_count",
    ] + [
        f"cust_skin_{st}_{suffix}"
        for st in ["dry", "oily", "combination", "normal"]
        for suffix in ["review_count", "rec_non_null_count"]
    ]
    for c in zero_fill_cols:
        prf[c] = prf[c].fillna(0).astype("Int64")

    # Scaled numerical review features (computed across products with non-null values)
    prf["log_review_count"] = np.log1p(prf["review_count"].astype("float64")).round(4)
    prf["avg_review_rating_zscore"] = safe_zscore(prf["avg_review_rating"])
    prf["recommendation_pct_zscore"] = safe_zscore(prf["recommendation_pct"])
    prf["avg_sentiment_score_zscore"] = safe_zscore(prf["avg_sentiment_score"])

    # Sanity-check correlation between sentiment score and rating across reviews (diagnostic only)
    diag = rev[["rating", "sentiment_score"]].dropna()
    corr_val = round(float(diag["rating"].astype("float64").corr(diag["sentiment_score"])), 4)
    return prf, corr_val


def main():
    print("Loading Phase 3 processed datasets (read-only)...")
    moist_df = pd.read_csv(MOISTURISERS_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)
    products_df = pd.read_csv(PRODUCTS_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)
    reviews_df = pd.read_csv(REVIEWS_PATH, dtype={"author_id": "string", "product_id": "string"}, low_memory=False)

    print(f"Loaded moisturisers: {moist_df.shape}, cleaned_products: {products_df.shape}, cleaned_reviews: {reviews_df.shape}")

    # 1. Build ingredient vocabulary
    vocab_df = build_ingredient_vocabulary(moist_df)
    vocab_path = os.path.join(FEATURES_DIR, "ingredient_vocabulary.csv")
    vocab_df.to_csv(vocab_path, index=False, encoding="utf-8")
    print(f"Saved ingredient_vocabulary.csv: {vocab_df.shape}")

    # 2. Build product features (strictly no review features)
    pf_df = build_product_features(moist_df, products_df, vocab_df)
    pf_path = os.path.join(FEATURES_DIR, "product_features.csv")
    pf_df.to_csv(pf_path, index=False, encoding="utf-8")
    print(f"Saved product_features.csv: {pf_df.shape}")

    # 3. Build separate product review summary features
    prf_df, sent_rating_corr = compute_product_review_features(reviews_df, moist_df)
    prf_path = os.path.join(FEATURES_DIR, "product_review_features.csv")
    prf_df.to_csv(prf_path, index=False, encoding="utf-8")
    print(f"Saved product_review_features.csv: {prf_df.shape} | Review sentiment-rating Pearson r: {sent_rating_corr}")

    # Emit structured summary JSON for reporting verification
    summary = {
        "moist_count": int(len(pf_df)),
        "products_with_reviews": int((prf_df["has_reviews"] == 1).sum()),
        "products_without_reviews": int((prf_df["has_reviews"] == 0).sum()),
        "unique_ingredients": int(len(vocab_df)),
        "product_features_shape": list(pf_df.shape),
        "product_review_features_shape": list(prf_df.shape),
        "ingredient_vocabulary_shape": list(vocab_df.shape),
        "sentiment_rating_corr": sent_rating_corr,
        "explicit_suitability_tag_count": int((pf_df["has_explicit_skin_suitability_tag"] == 1).sum()),
        "explicit_suitable_counts": {
            "dry_1": int((pf_df["explicit_suitable_dry"] == 1).sum()),
            "dry_0": int((pf_df["explicit_suitable_dry"] == 0).sum()),
            "dry_na": int(pf_df["explicit_suitable_dry"].isna().sum()),
            "oily_1": int((pf_df["explicit_suitable_oily"] == 1).sum()),
            "oily_0": int((pf_df["explicit_suitable_oily"] == 0).sum()),
            "oily_na": int(pf_df["explicit_suitable_oily"].isna().sum()),
            "combo_1": int((pf_df["explicit_suitable_combination"] == 1).sum()),
            "combo_0": int((pf_df["explicit_suitable_combination"] == 0).sum()),
            "combo_na": int(pf_df["explicit_suitable_combination"].isna().sum()),
            "normal_1": int((pf_df["explicit_suitable_normal"] == 1).sum()),
            "normal_0": int((pf_df["explicit_suitable_normal"] == 0).sum()),
            "normal_na": int(pf_df["explicit_suitable_normal"].isna().sum()),
        },
        "pf_missing": {k: int(v) for k, v in pf_df.isna().sum().items() if v > 0},
        "prf_missing": {k: int(v) for k, v in prf_df.isna().sum().items() if v > 0},
        "pf_dtypes": {k: str(v) for k, v in pf_df.dtypes.items()},
        "prf_dtypes": {k: str(v) for k, v in prf_df.dtypes.items()},
    }
    stats_out = os.path.join(BASE_DIR, "..", ".gemini", "antigravity", "brain", "5d64e513-6a29-4d60-b502-46a31ed80837", "scratch", "phase4_stats.json")
    # Save stats next to scratch only if exists, else skip
    scratch_dir = r"C:\Users\LOQ\.gemini\antigravity\brain\5d64e513-6a29-4d60-b502-46a31ed80837\scratch"
    if os.path.isdir(scratch_dir):
        with open(os.path.join(scratch_dir, "phase4_stats.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
