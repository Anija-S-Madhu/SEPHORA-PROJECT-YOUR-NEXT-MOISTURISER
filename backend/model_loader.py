"""Startup model & dataset loader for Phase 5 artifacts and Phase 3/4 datasets."""

import json
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import BackendConfig


class ModelLoadError(Exception):
    """Raised when required ML model artifacts or processed datasets are missing or corrupted."""


@dataclass
class ModelBundle:
    """Container holding loaded ML artifacts and aligned product/review tables."""

    content_model: Dict[str, Any]
    metadata: Dict[str, Any]
    moisturisers_df: pd.DataFrame
    product_features_df: pd.DataFrame
    review_features_df: pd.DataFrame
    ingredient_vocab_df: pd.DataFrame
    review_signals: Dict[str, Any]


def _ensure_file_exists(path: str, label: str) -> None:
    if not path or not os.path.isfile(path):
        raise ModelLoadError(f"Required {label} file not found at '{path}'.")


def _build_review_signals(
    review_features_df: pd.DataFrame,
    supported_skin_types: tuple,
    bayesian_m: float,
) -> Dict[str, Any]:
    """
    Compute Bayesian-smoothed review quality & customer-reported skin-type evidence
    using the exact Phase 5 formula, preserving NaN for cold-start products (has_reviews == 0).
    """
    has_rev = review_features_df["has_reviews"].astype(int).values == 1
    n_rev = review_features_df["review_count"].astype(float).values
    raw_avg = review_features_df["avg_review_rating"].astype(float).values
    rec_pct = review_features_df["recommendation_pct"].astype(float).values
    sent = review_features_df["avg_sentiment_score"].astype(float).values

    # Weighted global mean rating across reviewed products (no fabricated priors for cold-start)
    valid_mask = has_rev & ~np.isnan(raw_avg) & (n_rev > 0)
    if np.any(valid_mask):
        global_rating_mean = float(np.average(raw_avg[valid_mask], weights=n_rev[valid_mask]))
    else:
        global_rating_mean = 4.0

    bayes_rating = np.full(len(review_features_df), np.nan, dtype=np.float64)
    bayes_rating[has_rev] = (
        (bayesian_m * global_rating_mean + n_rev[has_rev] * raw_avg[has_rev])
        / (bayesian_m + n_rev[has_rev])
    )
    bayes_rating_norm = np.where(np.isnan(bayes_rating), np.nan, (bayes_rating - 1.0) / 4.0)
    rec_norm = np.where(np.isnan(rec_pct), np.nan, rec_pct / 100.0)
    sent_norm = np.where(np.isnan(sent), np.nan, (sent + 1.0) / 2.0)

    log_pop = np.log1p(n_rev)
    log_pop_norm = log_pop / (log_pop.max() if log_pop.max() > 0 else 1.0)

    review_quality = np.full(len(review_features_df), np.nan, dtype=np.float64)
    for i in range(len(review_features_df)):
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

    cust_skin_signals: Dict[str, np.ndarray] = {}
    for st in supported_skin_types:
        st_cnt = review_features_df[f"cust_skin_{st}_review_count"].astype(float).values
        st_rat = review_features_df[f"cust_skin_{st}_avg_rating"].astype(float).values
        st_rec = review_features_df[f"cust_skin_{st}_rec_pct"].astype(float).values
        st_sig = np.full(len(review_features_df), np.nan, dtype=np.float64)
        for i in range(len(review_features_df)):
            if not has_rev[i] or st_cnt[i] <= 0 or np.isnan(st_rat[i]):
                continue
            sm_rat = (10.0 * raw_avg[i] + st_cnt[i] * st_rat[i]) / (10.0 + st_cnt[i])
            sm_rat_norm = (sm_rat - 1.0) / 4.0
            if not np.isnan(st_rec[i]):
                st_sig[i] = 0.7 * sm_rat_norm + 0.3 * (st_rec[i] / 100.0)
            else:
                st_sig[i] = sm_rat_norm
        cust_skin_signals[st] = st_sig

    return {
        "has_reviews": has_rev,
        "review_count": n_rev,
        "global_rating_mean": global_rating_mean,
        "bayes_rating": bayes_rating,
        "review_quality": review_quality,
        "cust_skin_signals": cust_skin_signals,
    }


def load_model_bundle(config: BackendConfig) -> ModelBundle:
    """
    Load Phase 5 saved artifacts and Phase 3/4 processed datasets once at startup.
    Raises ModelLoadError on missing or corrupted artifacts.
    """
    _ensure_file_exists(config.model_path, "content-based model")
    _ensure_file_exists(config.metadata_path, "recommendation metadata")
    _ensure_file_exists(config.moisturisers_path, "moisturisers dataset")
    _ensure_file_exists(config.product_features_path, "product features dataset")
    _ensure_file_exists(config.product_review_features_path, "product review features dataset")
    _ensure_file_exists(config.ingredient_vocab_path, "ingredient vocabulary dataset")

    try:
        with open(config.model_path, "rb") as f:
            content_model = pickle.load(f)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load model artifact '{config.model_path}': {exc}") from exc

    required_model_keys: List[str] = [
        "product_ids",
        "pid_to_idx",
        "similarity_matrix",
        "explicit_suit_vectors",
        "ingredient_tfidf_vectorizer",
        "content_tfidf_vectorizer",
    ]
    if not isinstance(content_model, dict) or any(k not in content_model for k in required_model_keys):
        raise ModelLoadError("Loaded content_based_model.pkl is corrupted or missing required keys.")

    try:
        with open(config.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        raise ModelLoadError(f"Failed to parse metadata '{config.metadata_path}': {exc}") from exc

    if not isinstance(metadata, dict) or "tuned_hybrid_weights" not in metadata:
        raise ModelLoadError("Loaded recommendation_metadata.json is corrupted or missing 'tuned_hybrid_weights'.")

    try:
        moist_df = pd.read_csv(
            config.moisturisers_path,
            dtype={"product_id": "string", "brand_id": "string"},
            low_memory=False,
        )
        pf_df = pd.read_csv(
            config.product_features_path,
            dtype={"product_id": "string", "brand_id": "string"},
            low_memory=False,
        )
        prf_df = pd.read_csv(
            config.product_review_features_path,
            dtype={"product_id": "string"},
            low_memory=False,
        )
        vocab_df = pd.read_csv(config.ingredient_vocab_path, low_memory=False)
    except Exception as exc:
        raise ModelLoadError(f"Failed to read processed datasets: {exc}") from exc

    # Align all product DataFrames strictly to content_model['product_ids'] order
    model_pids = [str(p) for p in content_model["product_ids"]]
    try:
        moist_df = moist_df.set_index("product_id").loc[model_pids].reset_index()
        pf_df = pf_df.set_index("product_id").loc[model_pids].reset_index()
        prf_df = prf_df.set_index("product_id").loc[model_pids].reset_index()
    except KeyError as exc:
        raise ModelLoadError(f"Product ID alignment mismatch between model and CSV datasets: {exc}") from exc

    bayesian_m = float(metadata.get("review_model", {}).get("bayesian_smoothing_m", config.bayesian_smoothing_m))
    review_signals = _build_review_signals(prf_df, config.supported_skin_types, bayesian_m)

    return ModelBundle(
        content_model=content_model,
        metadata=metadata,
        moisturisers_df=moist_df,
        product_features_df=pf_df,
        review_features_df=prf_df,
        ingredient_vocab_df=vocab_df,
        review_signals=review_signals,
    )
