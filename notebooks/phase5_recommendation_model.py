"""
Phase 5 - Hybrid Recommendation Model Development
Project: SEPHORA - Predict Your Next Moisturiser

Inputs (read-only):
  - dataset/processed/moisturisers.csv
  - dataset/processed/cleaned_reviews.csv
  - dataset/processed/features/product_features.csv
  - notebooks/phase4_feature_engineering.py (for compute_product_review_features on train split ONLY)

Note: Full-data dataset/processed/features/product_review_features.csv is NEVER used
for model training or evaluation to prevent held-out test review leakage.

Outputs:
  - models/content_based_model.pkl
  - models/recommendation_metadata.json
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(BASE_DIR, "notebooks") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "notebooks"))

from phase4_feature_engineering import compute_product_review_features

PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
FEATURES_DIR = os.path.join(PROCESSED_DIR, "features")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MOISTURISERS_PATH = os.path.join(PROCESSED_DIR, "moisturisers.csv")
REVIEWS_PATH = os.path.join(PROCESSED_DIR, "cleaned_reviews.csv")
PRODUCT_FEATURES_PATH = os.path.join(FEATURES_DIR, "product_features.csv")

RANDOM_SEED = 42
SUPPORTED_SKIN_TYPES = ["dry", "oily", "combination", "normal"]


def create_chronological_split(reviews_df):
    """
    Reproducible chronological within-user split.

    Rules:
      1. Sort all reviews by (author_id, submission_time, product_id).
      2. Deduplicate multiple reviews by the same author for the same product_id
         (keeping chronologically latest) for split assignment so no (author_id, product_id)
         ever spans train and val/test.
      3. Single-product authors (n_prod == 1) go 100% into train_reviews; they are NOT
         included in personalised val/test evaluation.
      4. Multi-product authors:
         - If n_prod == 2: earliest -> train, latest -> test.
         - If n_prod >= 3: earlier -> train, 2nd latest -> val, latest -> test.
      5. All non-latest raw reviews of train pairs stay in train_reviews; val and test
         holdout items are excluded strictly from train_reviews.
    """
    rev = reviews_df.copy()
    rev["author_id"] = rev["author_id"].astype("string")
    rev["product_id"] = rev["product_id"].astype("string")
    rev["submission_time"] = rev["submission_time"].astype("string")

    rev_sorted = rev.sort_values(
        by=["author_id", "submission_time", "product_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # Unique (author_id, product_id) chronologically ordered
    up = rev_sorted.drop_duplicates(subset=["author_id", "product_id"], keep="last").copy()
    up["n_prod"] = up.groupby("author_id")["product_id"].transform("count")
    up["rank_desc"] = up.groupby("author_id").cumcount(ascending=False)

    # Assign split label per (author_id, product_id)
    up["split"] = "train"
    up.loc[(up["n_prod"] >= 2) & (up["rank_desc"] == 0), "split"] = "test"
    up.loc[(up["n_prod"] >= 3) & (up["rank_desc"] == 1), "split"] = "val"

    split_map = up[["author_id", "product_id", "split"]].copy()

    # Map back onto all cleaned_reviews rows so even repeated same-product reviews respect split
    rev_split = rev_sorted.merge(split_map, on=["author_id", "product_id"], how="left")
    train_reviews = rev_split[rev_split["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_reviews = up[up["split"] == "val"].drop(columns=["split", "n_prod", "rank_desc"]).reset_index(drop=True)
    test_reviews = up[up["split"] == "test"].drop(columns=["split", "n_prod", "rank_desc"]).reset_index(drop=True)

    split_stats = {
        "total_cleaned_reviews": int(len(rev)),
        "total_unique_authors": int(up["author_id"].nunique()),
        "single_product_authors": int((up.groupby("author_id")["n_prod"].first() == 1).sum()),
        "multi_product_authors_ge2": int((up.groupby("author_id")["n_prod"].first() >= 2).sum()),
        "multi_product_authors_ge3": int((up.groupby("author_id")["n_prod"].first() >= 3).sum()),
        "train_review_rows": int(len(train_reviews)),
        "val_review_rows": int(len(val_reviews)),
        "test_review_rows": int(len(test_reviews)),
    }
    return train_reviews, val_reviews, test_reviews, split_stats


def build_content_based_model(product_features_df, block_weights=None):
    """
    Build content-based representation & 404x404 cosine similarity matrix strictly
    from product_features.csv (zero review leakage).
    """
    if block_weights is None:
        block_weights = {
            "content_tfidf": 1.0,
            "ingredient_tfidf": 1.2,
            "highlights_suitability": 0.9,
            "actives_ingredients": 0.8,
            "price": 0.35,
        }

    pf = product_features_df.copy().reset_index(drop=True)
    product_ids = pf["product_id"].astype(str).tolist()
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}

    # 1. Content TF-IDF (brand + name + category + highlights + ingredients)
    content_tfidf_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=5000,
        sublinear_tf=True,
    )
    X_content = content_tfidf_vec.fit_transform(pf["content_text"].fillna(""))
    X_content = normalize(X_content, norm="l2")

    # 2. Ingredient TF-IDF (atomic normalized INCI tokens)
    ing_tfidf_vec = TfidfVectorizer(
        token_pattern=r"\S+",
        ngram_range=(1, 1),
        min_df=1,
        sublinear_tf=True,
    )
    X_ing = ing_tfidf_vec.fit_transform(pf["ingredients_text_for_tfidf"].fillna(""))
    X_ing = normalize(X_ing, norm="l2")

    # 3. Highlights + Explicit Skin Suitability binary block
    hl_cols = [c for c in pf.columns if c.startswith("hl_")] + ["is_night_cream"]
    suit_cols = [
        "explicit_suitable_dry",
        "explicit_suitable_oily",
        "explicit_suitable_combination",
        "explicit_suitable_normal",
    ]
    X_hl_raw = pf[hl_cols + suit_cols].astype("float64").fillna(0.0).values
    X_hl = normalize(csr_matrix(X_hl_raw), norm="l2")

    # 4. Ingredient binary & active family block
    ing_bin_cols = [c for c in pf.columns if c.startswith("ing_") and c not in ("ing_count",)]
    X_act_raw = pf[ing_bin_cols].astype("float64").fillna(0.0).values
    X_act = normalize(csr_matrix(X_act_raw), norm="l2")

    # 5. Price representation (scaled min-max price + log price min-max)
    log_p = pf["log_price_usd"].astype("float64").values
    log_p_scaled = (log_p - log_p.min()) / (log_p.max() - log_p.min())
    X_price_raw = np.column_stack([pf["price_usd_minmax"].astype("float64").values, log_p_scaled])
    X_price = normalize(csr_matrix(X_price_raw), norm="l2")

    # Weighted concatenation & final L2 normalization
    X_combined = hstack([
        X_content * block_weights["content_tfidf"],
        X_ing * block_weights["ingredient_tfidf"],
        X_hl * block_weights["highlights_suitability"],
        X_act * block_weights["actives_ingredients"],
        X_price * block_weights["price"],
    ]).tocsr()
    X_combined = normalize(X_combined, norm="l2")

    sim_matrix = cosine_similarity(X_combined)
    # Zero self-similarity when scoring item-to-item, keep full matrix in artifact
    np.fill_diagonal(sim_matrix, 1.0)

    # Precompute explicit suitability matrix (404 x 4): +1 explicit yes, 0 explicit no, NaN untagged
    explicit_suit_matrix = {}
    for st in SUPPORTED_SKIN_TYPES:
        col = pf[f"explicit_suitable_{st}"].astype("float64")
        vals = np.where(col.isna(), np.nan, np.where(col == 1.0, 1.0, 0.0))
        explicit_suit_matrix[st] = vals

    artifact = {
        "product_ids": product_ids,
        "pid_to_idx": pid_to_idx,
        "block_weights": block_weights,
        "content_tfidf_vectorizer": content_tfidf_vec,
        "ingredient_tfidf_vectorizer": ing_tfidf_vec,
        "hl_cols": hl_cols,
        "suit_cols": suit_cols,
        "ing_bin_cols": ing_bin_cols,
        "feature_matrix": X_combined,
        "similarity_matrix": sim_matrix.astype(np.float32),
        "explicit_suit_vectors": explicit_suit_matrix,
        "price_usd": pf["price_usd"].astype(np.float64).values,
        "price_inr": pf["price_inr"].astype(np.float64).values,
        "has_ingredients": pf["has_ingredients"].astype(int).values,
        "has_highlights": pf["has_highlights"].astype(int).values,
        "has_explicit_suitability": pf["has_explicit_skin_suitability_tag"].astype(int).values,
    }
    return artifact


def build_train_review_signals(train_reviews_df, moist_df, bayesian_m=20.0):
    """
    Compute product review signals STRICTLY from train_reviews_df.
    Cold-start products (review_count == 0) retain NaN for rating/rec/sentiment
    and are NEVER given fabricated ratings.
    """
    prf_train, _ = compute_product_review_features(train_reviews_df, moist_df)
    prf_train = prf_train.set_index("product_id").loc[moist_df["product_id"].astype("string")].reset_index()

    has_rev = prf_train["has_reviews"].astype(int).values == 1
    n_rev = prf_train["review_count"].astype(float).values
    raw_avg = prf_train["avg_review_rating"].astype(float).values
    rec_pct = prf_train["recommendation_pct"].astype(float).values
    sent = prf_train["avg_sentiment_score"].astype(float).values

    # Global training means across reviewed products (used only for Bayesian smoothing of reviewed items!)
    global_rating_mean = float(train_reviews_df["rating"].mean())
    global_rec_mean = float(train_reviews_df["is_recommended"].dropna().mean() * 100.0)

    # Bayesian-smoothed rating & recommendation ONLY where has_reviews == True; NaN for cold-start!
    bayes_rating = np.full(len(prf_train), np.nan, dtype=np.float64)
    bayes_rating[has_rev] = (
        (bayesian_m * global_rating_mean + n_rev[has_rev] * raw_avg[has_rev])
        / (bayesian_m + n_rev[has_rev])
    )
    # Normalize Bayesian rating from [1, 5] -> [0, 1]
    bayes_rating_norm = np.where(np.isnan(bayes_rating), np.nan, (bayes_rating - 1.0) / 4.0)

    # Recommendation % normalized [0, 1] (NaN preserved)
    rec_norm = np.where(np.isnan(rec_pct), np.nan, rec_pct / 100.0)

    # Sentiment normalized from [-1, 1] -> [0, 1] (NaN preserved)
    sent_norm = np.where(np.isnan(sent), np.nan, (sent + 1.0) / 2.0)

    # Log-popularity normalized [0, 1] across reviewed items (0.0 for cold-start in popularity baseline)
    log_pop = np.log1p(n_rev)
    log_pop_norm = log_pop / (log_pop.max() if log_pop.max() > 0 else 1.0)

    # Overall review quality signal (NaN for cold-start!)
    review_quality = np.full(len(prf_train), np.nan, dtype=np.float64)
    for i in range(len(prf_train)):
        if not has_rev[i]:
            continue
        parts = [bayes_rating_norm[i], log_pop_norm[i]]
        weights = [0.45, 0.25]
        if not np.isnan(rec_norm[i]):
            parts.append(rec_norm[i])
            weights.append(0.15)
        if not np.isnan(sent_norm[i]):
            parts.append(sent_norm[i])
            weights.append(0.15)
        review_quality[i] = float(np.average(parts, weights=weights))

    # Customer-reported skin-type evidence (NaN if product has 0 reviews OR 0 reviews for that skin type)
    cust_skin_signals = {}
    for st in SUPPORTED_SKIN_TYPES:
        st_cnt = prf_train[f"cust_skin_{st}_review_count"].astype(float).values
        st_rat = prf_train[f"cust_skin_{st}_avg_rating"].astype(float).values
        st_rec = prf_train[f"cust_skin_{st}_rec_pct"].astype(float).values
        st_sig = np.full(len(prf_train), np.nan, dtype=np.float64)
        for i in range(len(prf_train)):
            if not has_rev[i] or st_cnt[i] <= 0 or np.isnan(st_rat[i]):
                continue
            # Bayesian smooth skin-type rating toward product's own train rating (shrink small-n skin counts)
            sm_rat = (10.0 * raw_avg[i] + st_cnt[i] * st_rat[i]) / (10.0 + st_cnt[i])
            sm_rat_norm = (sm_rat - 1.0) / 4.0
            if not np.isnan(st_rec[i]):
                st_sig[i] = 0.7 * sm_rat_norm + 0.3 * (st_rec[i] / 100.0)
            else:
                st_sig[i] = sm_rat_norm
        cust_skin_signals[st] = st_sig

    return {
        "prf_train": prf_train,
        "has_reviews": has_rev,
        "review_count": n_rev,
        "global_rating_mean": global_rating_mean,
        "global_rec_mean": global_rec_mean,
        "review_quality": review_quality,
        "cust_skin_signals": cust_skin_signals,
    }


def score_candidates_for_user(
    content_artifact,
    review_signals,
    liked_pids_weights,
    disliked_pids=None,
    skin_type=None,
    exclude_pids=None,
    weights=None,
):
    """
    Score all 404 products for a user under:
      - 'content_only': weights = (1, 0, 0, 0)
      - 'review_only': weights = (0, 1, 0, 0)
      - 'hybrid': weights = (w_content, w_review, w_skin_explicit, w_skin_cust)

    Cold-start products (has_reviews == False) have NaN review signals:
      - In 'review_only', cold-start products score -1.0 (below reviewed items).
      - In 'hybrid', when review/cust-skin signals are NaN for a cold-start product,
        only non-missing product-information components (content + explicit skin fit)
        are combined and renormalized so no ratings are fabricated and all 404 products
        remain eligible.
    """
    if weights is None:
        weights = {"content": 0.45, "review": 0.35, "skin_explicit": 0.10, "skin_cust": 0.10}

    pid_to_idx = content_artifact["pid_to_idx"]
    sim_mat = content_artifact["similarity_matrix"]
    n_items = len(content_artifact["product_ids"])

    # 1. Content similarity score to user's training profile
    if liked_pids_weights:
        idxs = []
        wts = []
        for pid, w in liked_pids_weights:
            if pid in pid_to_idx:
                idxs.append(pid_to_idx[pid])
                wts.append(w)
        if idxs:
            wts_arr = np.array(wts, dtype=np.float64)
            wts_arr = wts_arr / wts_arr.sum()
            content_scores = np.dot(wts_arr, sim_mat[idxs, :]).astype(np.float64)
        else:
            content_scores = np.zeros(n_items, dtype=np.float64)
    else:
        content_scores = np.zeros(n_items, dtype=np.float64)

    # Mild penalty for items similar to explicitly disliked (1-2 star) training items
    if disliked_pids:
        d_idxs = [pid_to_idx[p] for p in disliked_pids if p in pid_to_idx]
        if d_idxs:
            dislike_sim = sim_mat[d_idxs, :].mean(axis=0)
            content_scores = np.clip(content_scores - 0.15 * dislike_sim, 0.0, 1.0)

    # 2. Explicit skin suitability score & customer skin-type evidence (NaN when unavailable)
    st_clean = str(skin_type).strip().lower() if pd.notna(skin_type) else ""
    if st_clean in SUPPORTED_SKIN_TYPES:
        exp_score = content_artifact["explicit_suit_vectors"][st_clean]
        cust_skin_vec = review_signals["cust_skin_signals"][st_clean]
    else:
        exp_score = np.full(n_items, np.nan, dtype=np.float64)
        cust_skin_vec = np.full(n_items, np.nan, dtype=np.float64)

    rev_qual = review_signals["review_quality"]

    # 3. Combine components without inventing missing review or suitability signals
    w_c = weights["content"]
    w_r = weights["review"]
    w_se = weights["skin_explicit"]
    w_sc = weights["skin_cust"]

    # Pure review baseline fast path
    if w_c == 0 and w_se == 0 and w_sc == 0 and w_r > 0:
        final_scores = np.where(np.isnan(rev_qual), -1.0, rev_qual)
    else:
        # Vectorized availability-aware weighted average (renormalizes over non-NaN signals)
        num = w_c * content_scores
        den = np.full(n_items, w_c, dtype=np.float64)

        has_rq = ~np.isnan(rev_qual)
        num = np.where(has_rq, num + w_r * rev_qual, num)
        den = np.where(has_rq, den + w_r, den)

        if st_clean in SUPPORTED_SKIN_TYPES:
            if w_se > 0:
                has_es = ~np.isnan(exp_score)
                num = np.where(has_es, num + w_se * exp_score, num)
                den = np.where(has_es, den + w_se, den)
            if w_sc > 0:
                has_cs = ~np.isnan(cust_skin_vec)
                num = np.where(has_cs, num + w_sc * cust_skin_vec, num)
                den = np.where(has_cs, den + w_sc, den)

        final_scores = np.where(den > 0, num / den, 0.0)

    # Exclude already-seen training items from "next moisturiser" ranking
    if exclude_pids:
        for pid in exclude_pids:
            if pid in pid_to_idx:
                final_scores[pid_to_idx[pid]] = -np.inf

    return final_scores


def build_eval_user_histories(train_reviews, eval_df):
    """
    Build evaluation query records for eligible users in eval_df who have:
      - held-out positive item (rating >= 4) in eval_df
      - at least 1 positive item (rating >= 4) in train_reviews
    Also returns total users in eval_df for full transparency.
    """
    # Group train reviews per author
    eval_authors = set(eval_df["author_id"].astype(str).unique())
    tr_sub = train_reviews[train_reviews["author_id"].isin(eval_authors)].copy()

    tr_by_author = {}
    for aid, grp in tr_sub.groupby("author_id", sort=False):
        liked = []
        disliked = []
        seen = set()
        skin_types = grp["skin_type"].dropna().tolist()
        st = skin_types[-1] if skin_types else None
        for _, row in grp.iterrows():
            pid = str(row["product_id"])
            seen.add(pid)
            rat = float(row["rating"])
            if rat >= 4.0:
                liked.append((pid, 1.0 if rat == 4.0 else 1.5))
            elif rat <= 2.0:
                disliked.append(pid)
        tr_by_author[str(aid)] = {
            "liked": liked,
            "disliked": disliked,
            "seen": seen,
            "skin_type": st,
        }

    queries = []
    for _, row in eval_df.iterrows():
        aid = str(row["author_id"])
        target_pid = str(row["product_id"])
        target_rat = float(row["rating"])
        if target_rat < 4.0:
            continue
        hist = tr_by_author.get(aid)
        if not hist or not hist["liked"]:
            continue
        st = row["skin_type"] if pd.notna(row["skin_type"]) else hist["skin_type"]
        queries.append({
            "author_id": aid,
            "target_pid": target_pid,
            "liked": hist["liked"],
            "disliked": hist["disliked"],
            "exclude_pids": hist["seen"],
            "skin_type": st,
        })
    return queries


def evaluate_queries(queries, content_artifact, review_signals, weights, k_list=(5, 10, 20), max_queries=None):
    """Compute Precision@K, Recall@K, NDCG@K, and Catalog Coverage across evaluation queries."""
    pid_to_idx = content_artifact["pid_to_idx"]
    n_items = len(content_artifact["product_ids"])
    max_k = max(k_list)

    if max_queries is not None and len(queries) > max_queries:
        rng = np.random.default_rng(RANDOM_SEED)
        sel = rng.choice(len(queries), size=max_queries, replace=False)
        eval_q = [queries[i] for i in sel]
    else:
        eval_q = queries

    hits_at_k = {k: 0 for k in k_list}
    ndcg_at_k = {k: 0.0 for k in k_list}
    rec_items_at_k = {k: set() for k in k_list}

    for q in eval_q:
        target_idx = pid_to_idx[q["target_pid"]]
        scores = score_candidates_for_user(
            content_artifact=content_artifact,
            review_signals=review_signals,
            liked_pids_weights=q["liked"],
            disliked_pids=q["disliked"],
            skin_type=q["skin_type"],
            exclude_pids=q["exclude_pids"],
            weights=weights,
        )
        # Top max_k indices sorted descending
        top_part = np.argpartition(scores, -max_k)[-max_k:]
        top_sorted = top_part[np.argsort(scores[top_part])[::-1]]

        for k in k_list:
            topk = top_sorted[:k]
            rec_items_at_k[k].update(topk.tolist())
            # Single held-out positive item per user -> Recall@K = hit (0 or 1), Precision@K = hit / K
            pos_matches = np.where(topk == target_idx)[0]
            if len(pos_matches) > 0:
                rank = int(pos_matches[0]) + 1
                hits_at_k[k] += 1
                ndcg_at_k[k] += 1.0 / np.log2(rank + 1.0)

    n_q = len(eval_q)
    metrics = {"n_queries": n_q}
    for k in k_list:
        metrics[f"Precision@{k}"] = round(hits_at_k[k] / (n_q * k), 5)
        metrics[f"Recall@{k}"] = round(hits_at_k[k] / n_q, 5)
        metrics[f"NDCG@{k}"] = round(ndcg_at_k[k] / n_q, 5)
        metrics[f"Coverage@{k}"] = round(len(rec_items_at_k[k]) / n_items, 4)
        metrics[f"UniqueItems@{k}"] = len(rec_items_at_k[k])
    return metrics


def tune_hybrid_weights_on_validation(val_queries, content_artifact, review_signals):
    """
    Tune hybrid weights strictly on validation queries (never touching test_reviews).
    Explores content, review, explicit skin suitability, and customer skin-type weights.
    """
    candidates = []
    # Systematic grid over content vs review vs skin signals (summing to 1.0)
    for w_c in [0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65]:
        for w_r in [0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65]:
            rem = round(1.0 - w_c - w_r, 4)
            if rem < -1e-6 or rem > 0.25:
                continue
            rem = max(0.0, rem)
            if rem == 0.0:
                candidates.append({"content": w_c, "review": w_r, "skin_explicit": 0.0, "skin_cust": 0.0})
            else:
                half = round(rem / 2.0, 4)
                candidates.append({"content": w_c, "review": w_r, "skin_explicit": half, "skin_cust": round(rem - half, 4)})
                candidates.append({"content": w_c, "review": w_r, "skin_explicit": rem, "skin_cust": 0.0})
                candidates.append({"content": w_c, "review": w_r, "skin_explicit": 0.0, "skin_cust": rem})

    # Deduplicate candidate weight configs
    seen_cfg = set()
    unique_candidates = []
    for c in candidates:
        key = (c["content"], c["review"], c["skin_explicit"], c["skin_cust"])
        if key not in seen_cfg:
            seen_cfg.add(key)
            unique_candidates.append(c)

    # Evaluate baselines + all hybrid candidates on validation
    results = []
    baseline_cfgs = [
        ("Content-Only", {"content": 1.0, "review": 0.0, "skin_explicit": 0.0, "skin_cust": 0.0}),
        ("Review/Popularity-Only", {"content": 0.0, "review": 1.0, "skin_explicit": 0.0, "skin_cust": 0.0}),
    ]
    for name, cfg in baseline_cfgs:
        m = evaluate_queries(val_queries, content_artifact, review_signals, cfg, k_list=(5, 10, 20))
        results.append({"name": name, "weights": cfg, "metrics": m})

    best_ndcg = -1.0
    best_cfg = None
    best_metrics = None
    for cfg in unique_candidates:
        m = evaluate_queries(val_queries, content_artifact, review_signals, cfg, k_list=(5, 10, 20))
        results.append({"name": "Hybrid-Grid", "weights": cfg, "metrics": m})
        if m["NDCG@10"] > best_ndcg:
            best_ndcg = m["NDCG@10"]
            best_cfg = cfg
            best_metrics = m

    return best_cfg, best_metrics, results


def main():
    print("Loading Phase 3/4 datasets (read-only)...")
    moist_df = pd.read_csv(MOISTURISERS_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)
    reviews_df = pd.read_csv(REVIEWS_PATH, dtype={"author_id": "string", "product_id": "string"}, low_memory=False)
    pf_df = pd.read_csv(PRODUCT_FEATURES_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)

    print("1. Creating reproducible chronological train/val/test split...")
    train_reviews, val_reviews, test_reviews, split_stats = create_chronological_split(reviews_df)
    print("Split stats:", split_stats)

    print("2. Building content-based model from product_features.csv...")
    content_artifact = build_content_based_model(pf_df)
    cb_path = os.path.join(MODELS_DIR, "content_based_model.pkl")
    with open(cb_path, "wb") as f:
        pickle.dump(content_artifact, f)
    print(f"Saved {cb_path}")

    print("3. Computing training-only review signals (no val/test leakage)...")
    review_signals = build_train_review_signals(train_reviews, moist_df, bayesian_m=20.0)
    print(
        f"Train-only reviewed products: {int(review_signals['has_reviews'].sum())}/404 | "
        f"Cold-start (0 train reviews): {int((~review_signals['has_reviews']).sum())}"
    )

    print("4. Tuning hybrid weights strictly on validation split...")
    val_queries = build_eval_user_histories(train_reviews, val_reviews)
    print(f"Eligible validation queries: {len(val_queries):,} (out of {len(val_reviews):,} val users)")
    best_weights, best_val_metrics, grid_results = tune_hybrid_weights_on_validation(
        val_queries, content_artifact, review_signals
    )
    print("Validation baselines & best hybrid:")
    for r in grid_results[:2]:
        print(f"  {r['name']}: NDCG@10={r['metrics']['NDCG@10']}, Recall@10={r['metrics']['Recall@10']}, Coverage@10={r['metrics']['Coverage@10']}")
    print(f"  Best Tuned Hybrid {best_weights}: NDCG@10={best_val_metrics['NDCG@10']}, Recall@10={best_val_metrics['Recall@10']}, Coverage@10={best_val_metrics['Coverage@10']}")

    # Sort top 5 grid results for metadata transparency
    hybrid_only = sorted(
        [r for r in grid_results if r["name"] == "Hybrid-Grid"],
        key=lambda x: -x["metrics"]["NDCG@10"],
    )[:5]

    metadata = {
        "project": "SEPHORA - Predict Your Next Moisturiser",
        "phase": "Phase 5 - Hybrid Recommendation Model Development",
        "random_seed": RANDOM_SEED,
        "total_products": int(len(pf_df)),
        "train_reviewed_products": int(review_signals["has_reviews"].sum()),
        "train_cold_start_products": int((~review_signals["has_reviews"]).sum()),
        "supported_skin_types": SUPPORTED_SKIN_TYPES,
        "split_strategy": {
            "method": "chronological_within_user",
            "tie_breaker": "product_id ascending",
            "single_product_users_policy": "retained in train_reviews for product signals; excluded from personalised evaluation",
            "multi_product_2_policy": "earliest -> train, latest -> test",
            "multi_product_3plus_policy": "earlier -> train, 2nd latest -> val, latest -> test",
            **split_stats,
            "eligible_val_queries": len(val_queries),
        },
        "content_model": {
            "artifact_path": "models/content_based_model.pkl",
            "block_weights": content_artifact["block_weights"],
            "feature_matrix_shape": list(content_artifact["feature_matrix"].shape),
            "similarity_metric": "cosine_similarity",
        },
        "review_model": {
            "bayesian_smoothing_m": 20.0,
            "global_train_rating_mean": round(review_signals["global_rating_mean"], 4),
            "global_train_rec_pct_mean": round(review_signals["global_rec_mean"], 2),
            "cold_start_handling": "NaN preserved; no fabricated ratings; hybrid falls back to content + explicit skin suitability",
        },
        "tuned_hybrid_weights": best_weights,
        "validation_baselines": [r for r in grid_results[:2]],
        "validation_top5_hybrid_configs": hybrid_only,
    }

    meta_path = os.path.join(MODELS_DIR, "recommendation_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {meta_path}")


if __name__ == "__main__":
    main()
