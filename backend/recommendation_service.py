"""Recommendation & catalog service built on Phase 5 saved ML artifacts."""

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .config import BackendConfig
from .model_loader import ModelBundle
from .validators import APIValidationError


# Transparent cosmetic ingredient family synonyms for matching user ingredient terms
# strictly against normalized INCI ingredient strings (never against highlights).
INGREDIENT_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "hyaluronic acid": ("hyaluron",),
    "hyaluronic": ("hyaluron",),
    "sodium hyaluronate": ("hyaluron",),
    "vitamin c": ("ascorb", "vitamin c"),
    "ascorbic acid": ("ascorb",),
    "fragrance": ("fragrance", "parfum"),
    "parfum": ("fragrance", "parfum"),
    "paraben": ("paraben",),
    "parabens": ("paraben",),
    "sulfate": ("sulfate", "sulphate"),
    "sulfates": ("sulfate", "sulphate"),
    "silicone": ("dimethicone", "silicone", "siloxane", "methicone"),
    "silicones": ("dimethicone", "silicone", "siloxane", "methicone"),
    "ceramide": ("ceramide",),
    "ceramides": ("ceramide",),
    "peptide": ("peptide",),
    "peptides": ("peptide",),
    "niacinamide": ("niacinamide",),
    "retinol": ("retinol", "retinal", "retinyl"),
    "retinoid": ("retinol", "retinal", "retinyl", "bakuchiol"),
    "salicylic acid": ("salicylic acid",),
    "bha": ("salicylic acid",),
    "glycolic acid": ("glycolic acid",),
    "lactic acid": ("lactic acid",),
    "aha": ("glycolic acid", "lactic acid", "mandelic acid"),
    "squalane": ("squalane", "squalene"),
    "glycerin": ("glycerin",),
}


def _clean_val(val: Any) -> Any:
    """Convert pandas/numpy NA or NaN values into JSON-safe Python None."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _to_tfidf_token(ing: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", ing.lower()).strip("_")


def _split_pipe_list(val: Any) -> List[str]:
    if val is None or pd.isna(val):
        return []
    return [part.strip() for part in str(val).split("|") if part.strip()]


class RecommendationService:
    """Stateless-per-request service backed by startup-loaded ModelBundle."""

    def __init__(self, bundle: ModelBundle, config: BackendConfig):
        self.bundle = bundle
        self.config = config

        self.content_model = bundle.content_model
        self.metadata = bundle.metadata
        self.moist_df = bundle.moisturisers_df
        self.pf_df = bundle.product_features_df
        self.prf_df = bundle.review_features_df
        self.vocab_df = bundle.ingredient_vocab_df
        self.review_signals = bundle.review_signals

        self.product_ids: List[str] = [str(p) for p in self.content_model["product_ids"]]
        self.pid_to_idx: Dict[str, int] = {pid: i for i, pid in enumerate(self.product_ids)}
        self.valid_product_ids: Set[str] = set(self.product_ids)
        self.n_items = len(self.product_ids)

        # Precompute normalized ingredient token lists and TF-IDF matrix once at startup
        self.product_ing_lists: List[List[str]] = [
            _split_pipe_list(v) for v in self.pf_df["ingredients_normalized"].tolist()
        ]
        self.has_ingredients: np.ndarray = self.pf_df["has_ingredients"].astype(int).values == 1

        ing_vec = self.content_model["ingredient_tfidf_vectorizer"]
        self.X_ing_tfidf = normalize(
            ing_vec.transform(self.pf_df["ingredients_text_for_tfidf"].fillna("")),
            norm="l2",
        )

        # Load Phase 5 weights directly from metadata without altering them
        self.existing_user_weights: Dict[str, float] = dict(self.metadata["tuned_hybrid_weights"])
        self.new_user_weights: Dict[str, float] = self._resolve_skin_aware_weights()

    def _resolve_skin_aware_weights(self) -> Dict[str, float]:
        """Read Skin-Aware Reference weights from Phase 5 metadata if present."""
        models = self.metadata.get("test_evaluation", {}).get("models", [])
        for entry in models:
            if "Skin-Aware" in str(entry.get("name", "")):
                return dict(entry["weights"])
        return {"content": 0.42, "review": 0.50, "skin_explicit": 0.03, "skin_cust": 0.05}

    def _ingredient_matches_term(self, ing_tokens: List[str], term: str) -> bool:
        """Check whether a normalized product ingredient list matches a user ingredient query term."""
        t_low = term.strip().lower()
        if not t_low or not ing_tokens:
            return False
        patterns = INGREDIENT_SYNONYMS.get(t_low, (t_low,))
        for tok in ing_tokens:
            for pat in patterns:
                if pat in tok:
                    return True
        return False

    def _serialize_product(
        self,
        idx: int,
        include_details: bool = False,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Serialize a product at row index `idx` strictly from actual dataset fields."""
        m = self.moist_df.iloc[idx]
        pf = self.pf_df.iloc[idx]
        prf = self.prf_df.iloc[idx]

        ing_avail = bool(self.has_ingredients[idx])
        ing_list = self.product_ing_lists[idx] if ing_avail else []
        highlights_list = _split_pipe_list(pf["highlights_clean"])
        has_reviews = bool(int(prf["has_reviews"]) == 1)

        explicit_suitability = {}
        for st in self.config.supported_skin_types:
            val = pf[f"explicit_suitable_{st}"]
            explicit_suitability[st] = None if pd.isna(val) else bool(int(val) == 1)

        record: Dict[str, Any] = {
            "product_id": str(m["product_id"]),
            "product_name": str(m["product_name"]),
            "brand_id": str(m["brand_id"]),
            "brand_name": str(m["brand_name"]),
            "primary_category": _clean_val(m["primary_category"]),
            "secondary_category": _clean_val(m["secondary_category"]),
            "tertiary_category": _clean_val(m["tertiary_category"]),
            "price_inr": _clean_val(round(float(m["price_inr"]), 2)),
            "price_usd": _clean_val(round(float(m["price_usd"]), 2)),
            "price_tier": _clean_val(pf["price_tier"]),
            "size": _clean_val(m["size"]),
            "rating": _clean_val(m["rating"]),
            "avg_review_rating": _clean_val(prf["avg_review_rating"]),
            "review_count": int(prf["review_count"]),
            "has_reviews": has_reviews,
            "recommendation_pct": _clean_val(prf["recommendation_pct"]),
            "avg_sentiment_score": _clean_val(prf["avg_sentiment_score"]),
            "ingredients_available": ing_avail,
            "ingredients": ing_list,
            "highlights": highlights_list,
            "explicit_skin_suitability": explicit_suitability,
            "loves_count": _clean_val(m["loves_count"]),
            "sephora_exclusive": bool(int(m["sephora_exclusive"]) == 1),
            "online_only": bool(int(m["online_only"]) == 1),
            "out_of_stock": bool(int(m["out_of_stock"]) == 1),
        }

        if include_details:
            cust_skin_stats = {}
            for st in self.config.supported_skin_types:
                cust_skin_stats[st] = {
                    "review_count": int(prf[f"cust_skin_{st}_review_count"]),
                    "share_pct": _clean_val(prf[f"cust_skin_{st}_share_pct"]),
                    "avg_rating": _clean_val(prf[f"cust_skin_{st}_avg_rating"]),
                    "recommendation_pct": _clean_val(prf[f"cust_skin_{st}_rec_pct"]),
                    "avg_sentiment_score": _clean_val(prf[f"cust_skin_{st}_avg_sentiment"]),
                }
            record.update(
                {
                    "description": _clean_val(m["variation_desc"]),
                    "highlights_summary": _clean_val(pf["highlights_clean"]),
                    "variation_type": _clean_val(m["variation_type"]),
                    "variation_value": _clean_val(m["variation_value"]),
                    "size_ml_approx": _clean_val(pf["size_ml_approx"]),
                    "price_per_ml_inr": _clean_val(pf["price_per_ml_inr"]),
                    "price_per_ml_usd": _clean_val(pf["price_per_ml_usd"]),
                    "price_note": self.config.price_note,
                    "ingredient_count": _clean_val(pf["ingredient_count"]),
                    "median_review_rating": _clean_val(prf["median_review_rating"]),
                    "pct_5_star_reviews": _clean_val(prf["pct_5_star_reviews"]),
                    "avg_helpfulness": _clean_val(prf["avg_helpfulness"]),
                    "customer_skin_type_stats": cust_skin_stats,
                    "skin_type_disclaimer": (
                        "customer_skin_type_stats reflects historical reviewers' self-reported skin types "
                        "and satisfaction, not medical or dermatological suitability."
                    ),
                }
            )

        if extra_fields:
            record.update(extra_fields)

        return record

    def get_health_status(self) -> Dict[str, Any]:
        """Return health check payload."""
        cold_start_count = int((~self.review_signals["has_reviews"]).sum())
        return {
            "success": True,
            "status": "healthy",
            "model_loaded": True,
            "api_available": True,
            "total_products": self.n_items,
            "reviewed_products": self.n_items - cold_start_count,
            "cold_start_products": cold_start_count,
            "model_artifacts": {
                "content_model": "models/content_based_model.pkl",
                "metadata": "models/recommendation_metadata.json",
            },
        }

    def list_products(
        self,
        page: int = 1,
        per_page: int = 20,
        brand: Optional[str] = None,
        tertiary_category: Optional[str] = None,
        skin_type: Optional[str] = None,
        min_budget: Optional[float] = None,
        max_budget: Optional[float] = None,
        search: Optional[str] = None,
        sort_by: str = "review_count",
    ) -> Dict[str, Any]:
        """Return paginated list of facial moisturisers with optional filtering."""
        mask = np.ones(self.n_items, dtype=bool)

        if brand:
            b_low = brand.strip().lower()
            mask &= self.moist_df["brand_name"].str.lower().str.contains(re.escape(b_low), na=False).values

        if tertiary_category:
            tc_low = tertiary_category.strip().lower()
            mask &= (self.moist_df["tertiary_category"].fillna("").str.lower() == tc_low).values

        if skin_type:
            st_low = skin_type.strip().lower()
            if st_low not in self.config.supported_skin_types:
                raise APIValidationError(
                    f"Unsupported skin_type '{skin_type}'. Supported: {list(self.config.supported_skin_types)}."
                )
            mask &= (self.pf_df[f"explicit_suitable_{st_low}"].fillna(0).astype(int).values == 1)

        prices_inr = self.moist_df["price_inr"].astype(float).values
        if min_budget is not None:
            mask &= prices_inr >= min_budget
        if max_budget is not None:
            mask &= prices_inr <= max_budget

        if search:
            q_low = search.strip().lower()
            name_match = self.moist_df["product_name"].str.lower().str.contains(re.escape(q_low), na=False).values
            brand_match = self.moist_df["brand_name"].str.lower().str.contains(re.escape(q_low), na=False).values
            mask &= (name_match | brand_match)

        indices = np.where(mask)[0]

        if sort_by == "price_asc":
            indices = indices[np.argsort(prices_inr[indices])]
        elif sort_by == "price_desc":
            indices = indices[np.argsort(prices_inr[indices])[::-1]]
        elif sort_by == "rating":
            rats = self.prf_df["avg_review_rating"].fillna(-1.0).astype(float).values
            indices = indices[np.argsort(rats[indices])[::-1]]
        elif sort_by == "name":
            names = self.moist_df["product_name"].str.lower().values
            indices = indices[np.argsort(names[indices])]
        else:
            revs = self.prf_df["review_count"].astype(int).values
            indices = indices[np.argsort(revs[indices])[::-1]]

        total_items = int(len(indices))
        total_pages = max(1, math.ceil(total_items / per_page)) if total_items > 0 else 0
        start = (page - 1) * per_page
        end = start + per_page
        page_indices = indices[start:end]

        items = [self._serialize_product(int(i), include_details=False) for i in page_indices]

        return {
            "success": True,
            "page": page,
            "per_page": per_page,
            "total_items": total_items,
            "total_pages": total_pages,
            "price_note": self.config.price_note,
            "products": items,
        }

    def get_product_details(self, product_id: str) -> Dict[str, Any]:
        """Return full metadata & review summary for a single moisturiser product."""
        pid = str(product_id).strip()
        if pid not in self.pid_to_idx:
            raise APIValidationError(
                f"Product '{product_id}' was not found in the moisturiser catalog.",
                status_code=404,
                details={"product_id": product_id},
            )
        idx = self.pid_to_idx[pid]
        return {
            "success": True,
            "product": self._serialize_product(idx, include_details=True),
        }

    def get_similar_products(self, product_id: str, limit: int = 5) -> Dict[str, Any]:
        """Return top-N similar products using the saved Phase 5 cosine similarity matrix."""
        pid = str(product_id).strip()
        if pid not in self.pid_to_idx:
            raise APIValidationError(
                f"Product '{product_id}' was not found in the moisturiser catalog.",
                status_code=404,
                details={"product_id": product_id},
            )
        idx = self.pid_to_idx[pid]
        sims = self.content_model["similarity_matrix"][idx].astype(np.float64).copy()
        sims[idx] = -np.inf  # Exclude query product itself

        top_indices = np.argsort(sims)[::-1][:limit]
        similar_items = [
            self._serialize_product(
                int(i),
                include_details=False,
                extra_fields={"similarity_score": round(float(sims[i]), 4)},
            )
            for i in top_indices
        ]

        return {
            "success": True,
            "source_product_id": pid,
            "source_product_name": str(self.moist_df.iloc[idx]["product_name"]),
            "total_results": len(similar_items),
            "similar_products": similar_items,
        }

    def get_available_filters(self) -> Dict[str, Any]:
        """Generate filter metadata strictly from actual loaded datasets."""
        prices_inr = self.moist_df["price_inr"].astype(float)
        prices_usd = self.moist_df["price_usd"].astype(float)

        brands = sorted(self.moist_df["brand_name"].dropna().unique().tolist())
        tertiary_cats = sorted(self.moist_df["tertiary_category"].dropna().unique().tolist())
        price_tiers = self.pf_df["price_tier"].dropna().unique().tolist()

        top_ingredients = [
            {
                "ingredient_name": str(row["ingredient_name"]),
                "product_count": int(row["product_count"]),
                "product_share_pct": float(row["product_share_pct"]),
            }
            for _, row in self.vocab_df.head(50).iterrows()
        ]

        # Highlight counts from actual moisturisers
        hl_counts: Dict[str, int] = {}
        for hls in self.pf_df["highlights_clean"].dropna():
            for tag in _split_pipe_list(hls):
                hl_counts[tag] = hl_counts.get(tag, 0) + 1
        top_highlights = [
            {"highlight": k, "product_count": v}
            for k, v in sorted(hl_counts.items(), key=lambda x: (-x[1], x[0]))[:25]
        ]

        return {
            "success": True,
            "total_products": self.n_items,
            "skin_types": [st.title() for st in self.config.supported_skin_types],
            "budget_inr": {
                "min": round(float(prices_inr.min()), 2),
                "max": round(float(prices_inr.max()), 2),
                "median": round(float(prices_inr.median()), 2),
                "price_note": self.config.price_note,
            },
            "budget_usd": {
                "min": round(float(prices_usd.min()), 2),
                "max": round(float(prices_usd.max()), 2),
                "median": round(float(prices_usd.median()), 2),
            },
            "price_tiers": price_tiers,
            "tertiary_categories": tertiary_cats,
            "brands": brands,
            "top_ingredients": top_ingredients,
            "top_highlights": top_highlights,
        }

    def _compute_preferred_ingredient_scores(
        self, preferred_ingredients: List[str]
    ) -> Tuple[np.ndarray, List[List[str]]]:
        """
        Compute preferred-ingredient relevance scores [0, 1] using:
          - Exact/synonym normalized ingredient match ratio (60%)
          - Cosine similarity from the saved Phase 5 ingredient_tfidf_vectorizer (40%)
        """
        n = self.n_items
        matched_lists: List[List[str]] = [[] for _ in range(n)]
        if not preferred_ingredients:
            return np.zeros(n, dtype=np.float64), matched_lists

        match_ratios = np.zeros(n, dtype=np.float64)
        for idx in range(n):
            if not self.has_ingredients[idx]:
                continue
            ing_tokens = self.product_ing_lists[idx]
            matched = [
                term for term in preferred_ingredients if self._ingredient_matches_term(ing_tokens, term)
            ]
            matched_lists[idx] = matched
            match_ratios[idx] = len(matched) / len(preferred_ingredients)

        # Build TF-IDF query string across normalized tokens and matched vocabulary synonyms
        query_tokens: List[str] = []
        for term in preferred_ingredients:
            t_low = term.strip().lower()
            query_tokens.append(_to_tfidf_token(t_low))
            for syn in INGREDIENT_SYNONYMS.get(t_low, ()):
                # Include matching vocabulary tfidf_tokens so e.g. 'hyaluronic acid' finds 'sodium_hyaluronate'
                vocab_hits = self.vocab_df[
                    self.vocab_df["ingredient_name"].str.contains(re.escape(syn), case=False, na=False)
                ]["tfidf_token"].head(5).tolist()
                query_tokens.extend(vocab_hits)

        query_str = " ".join(dict.fromkeys(query_tokens))
        ing_vec = self.content_model["ingredient_tfidf_vectorizer"]
        q_mat = normalize(ing_vec.transform([query_str]), norm="l2")
        tfidf_sims = cosine_similarity(q_mat, self.X_ing_tfidf).ravel()

        combined = np.where(
            self.has_ingredients,
            0.60 * match_ratios + 0.40 * np.clip(tfidf_sims, 0.0, 1.0),
            0.0,
        )
        return combined, matched_lists

    def recommend(self, validated: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate personalised recommendations using the Phase 5 hybrid engine:
          - Existing users (liked_products non-empty): Validation-Tuned Hybrid
          - New users (liked_products empty): Skin-Aware Hybrid
        """
        skin_type: Optional[str] = validated["skin_type"]
        min_budget: Optional[float] = validated["min_budget"]
        max_budget: Optional[float] = validated["max_budget"]
        preferred_ingredients: List[str] = validated["preferred_ingredients"]
        avoid_ingredients: List[str] = validated["avoid_ingredients"]
        liked_products: List[str] = validated["liked_products"]
        limit: int = validated["limit"]

        is_existing = len(liked_products) > 0
        user_type = "existing" if is_existing else "new"
        weights = self.existing_user_weights if is_existing else self.new_user_weights
        model_strategy = (
            "validation_tuned_hybrid" if is_existing else "skin_aware_hybrid"
        )

        # 1. Hard eligibility mask: budget + avoided ingredients + exclude liked products
        eligible = np.ones(self.n_items, dtype=bool)
        prices_inr = self.moist_df["price_inr"].astype(float).values
        if min_budget is not None:
            eligible &= prices_inr >= min_budget
        if max_budget is not None:
            eligible &= prices_inr <= max_budget

        excluded_unknown_ing = 0
        if avoid_ingredients:
            for idx in range(self.n_items):
                if not eligible[idx]:
                    continue
                # Never assume a product with missing ingredients is free of avoided ingredients
                if not self.has_ingredients[idx]:
                    eligible[idx] = False
                    excluded_unknown_ing += 1
                    continue
                ing_tokens = self.product_ing_lists[idx]
                if any(self._ingredient_matches_term(ing_tokens, term) for term in avoid_ingredients):
                    eligible[idx] = False

        if liked_products:
            for pid in liked_products:
                if pid in self.pid_to_idx:
                    eligible[self.pid_to_idx[pid]] = False

        # 2. Compute component scores
        pref_ing_scores, matched_pref_lists = self._compute_preferred_ingredient_scores(
            preferred_ingredients
        )

        if is_existing:
            liked_indices = [self.pid_to_idx[pid] for pid in liked_products]
            sim_mat = self.content_model["similarity_matrix"]
            content_scores = sim_mat[liked_indices, :].mean(axis=0).astype(np.float64)
        else:
            content_scores = pref_ing_scores.copy()

        # Skin suitability & customer skin-type signals (NaN where unavailable)
        if skin_type in self.config.supported_skin_types:
            exp_score = self.content_model["explicit_suit_vectors"][skin_type]
            cust_skin_vec = self.review_signals["cust_skin_signals"][skin_type]
        else:
            exp_score = np.full(self.n_items, np.nan, dtype=np.float64)
            cust_skin_vec = np.full(self.n_items, np.nan, dtype=np.float64)

        rev_qual = self.review_signals["review_quality"]

        w_c = float(weights["content"])
        w_r = float(weights["review"])
        w_se = float(weights["skin_explicit"])
        w_sc = float(weights["skin_cust"])

        # Availability-aware weighted combination (retains cold-start products without inventing ratings)
        num = w_c * content_scores
        den = np.full(self.n_items, w_c, dtype=np.float64)

        has_rq = ~np.isnan(rev_qual)
        num = np.where(has_rq, num + w_r * rev_qual, num)
        den = np.where(has_rq, den + w_r, den)

        if skin_type in self.config.supported_skin_types:
            if w_se > 0:
                has_es = ~np.isnan(exp_score)
                num = np.where(has_es, num + w_se * exp_score, num)
                den = np.where(has_es, den + w_se, den)
            if w_sc > 0:
                has_cs = ~np.isnan(cust_skin_vec)
                num = np.where(has_cs, num + w_sc * cust_skin_vec, num)
                den = np.where(has_cs, den + w_sc, den)

        base_hybrid_scores = np.where(den > 0, num / den, 0.0)

        # If an existing user also supplied preferred_ingredients, blend without distorting pure Phase 5 mode
        if is_existing and preferred_ingredients:
            final_scores = 0.80 * base_hybrid_scores + 0.20 * pref_ing_scores
        else:
            final_scores = base_hybrid_scores

        eligible_indices = np.where(eligible)[0]
        if len(eligible_indices) == 0:
            return {
                "success": True,
                "message": "No moisturisers matched all selected filters.",
                "user_type": user_type,
                "model_strategy": model_strategy,
                "weights_used": weights,
                "skin_type": skin_type.title() if skin_type else None,
                "budget_filter_inr": {"min": min_budget, "max": max_budget},
                "preferred_ingredients": preferred_ingredients,
                "avoid_ingredients": avoid_ingredients,
                "liked_products": liked_products,
                "excluded_unknown_ingredients_count": excluded_unknown_ing,
                "price_note": self.config.price_note,
                "total_eligible_candidates": 0,
                "total_results": 0,
                "recommendations": [],
            }

        sorted_eligible = eligible_indices[np.argsort(final_scores[eligible_indices])[::-1]]
        top_indices = sorted_eligible[:limit]

        recommendations = []
        for rank_idx, item_idx in enumerate(top_indices, start=1):
            i = int(item_idx)
            extra = {
                "rank": rank_idx,
                "recommendation_score": round(float(final_scores[i]), 4),
                "content_score": round(float(content_scores[i]), 4),
                "review_quality_score": _clean_val(
                    round(float(rev_qual[i]), 4) if not np.isnan(rev_qual[i]) else None
                ),
                "matched_preferred_ingredients": matched_pref_lists[i],
                "is_cold_start": bool(not self.review_signals["has_reviews"][i]),
            }
            recommendations.append(self._serialize_product(i, include_details=False, extra_fields=extra))

        return {
            "success": True,
            "message": "Recommendations generated successfully",
            "user_type": user_type,
            "model_strategy": model_strategy,
            "weights_used": weights,
            "skin_type": skin_type.title() if skin_type else None,
            "budget_filter_inr": {"min": min_budget, "max": max_budget},
            "preferred_ingredients": preferred_ingredients,
            "avoid_ingredients": avoid_ingredients,
            "liked_products": liked_products,
            "excluded_unknown_ingredients_count": excluded_unknown_ing,
            "price_note": self.config.price_note,
            "total_eligible_candidates": int(len(eligible_indices)),
            "total_results": len(recommendations),
            "recommendations": recommendations,
        }
