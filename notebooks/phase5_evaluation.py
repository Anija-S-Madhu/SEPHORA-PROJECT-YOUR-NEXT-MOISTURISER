"""
Phase 5 - Model Evaluation & Cold-Start Verification
Project: SEPHORA - Predict Your Next Moisturiser

Evaluates on the held-out chronological TEST split (never used during tuning):
  1. Content-Based Model (content = 1.0)
  2. Review / Popularity Baseline (review = 1.0)
  3. Validation-Tuned Hybrid Model (from models/recommendation_metadata.json)
  4. Skin-Aware Hybrid Reference (includes explicit suitability + customer skin-type evidence)

Also reports:
  - Per-skin-type metrics (dry, oily, combination, normal)
  - Cold-start product eligibility & handling verification (all 404 products)
  - Sample cold-start & skin-type recommendation diagnostics

Outputs:
  - Updates models/recommendation_metadata.json with test_evaluation results
  - Prints full structured evaluation summary
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(BASE_DIR, "notebooks") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "notebooks"))

from phase5_recommendation_model import (
    MOISTURISERS_PATH,
    REVIEWS_PATH,
    PRODUCT_FEATURES_PATH,
    MODELS_DIR,
    SUPPORTED_SKIN_TYPES,
    create_chronological_split,
    build_train_review_signals,
    build_eval_user_histories,
    evaluate_queries,
    score_candidates_for_user,
)


def main():
    print("Loading datasets and saved Phase 5 model artifacts...")
    moist_df = pd.read_csv(MOISTURISERS_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)
    reviews_df = pd.read_csv(REVIEWS_PATH, dtype={"author_id": "string", "product_id": "string"}, low_memory=False)
    pf_df = pd.read_csv(PRODUCT_FEATURES_PATH, dtype={"product_id": "string", "brand_id": "string"}, low_memory=False)

    cb_path = os.path.join(MODELS_DIR, "content_based_model.pkl")
    meta_path = os.path.join(MODELS_DIR, "recommendation_metadata.json")
    with open(cb_path, "rb") as f:
        content_artifact = pickle.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Reconstruct exact reproducible split & training-only review signals
    train_reviews, val_reviews, test_reviews, split_stats = create_chronological_split(reviews_df)
    review_signals = build_train_review_signals(train_reviews, moist_df, bayesian_m=20.0)

    # Build held-out test queries
    test_queries = build_eval_user_histories(train_reviews, test_reviews)
    print(f"Eligible TEST queries: {len(test_queries):,} (out of {len(test_reviews):,} held-out test users)")

    tuned_weights = metadata["tuned_hybrid_weights"]
    skin_aware_weights = {"content": 0.42, "review": 0.50, "skin_explicit": 0.03, "skin_cust": 0.05}

    model_configs = [
        ("Content-Based Model", {"content": 1.0, "review": 0.0, "skin_explicit": 0.0, "skin_cust": 0.0}),
        ("Review/Popularity Baseline", {"content": 0.0, "review": 1.0, "skin_explicit": 0.0, "skin_cust": 0.0}),
        ("Hybrid Model (Validation-Tuned)", tuned_weights),
        ("Hybrid Model (Skin-Aware Reference)", skin_aware_weights),
    ]

    test_results = []
    for name, w in model_configs:
        print(f"Evaluating {name} {w} on {len(test_queries):,} test queries...")
        m = evaluate_queries(test_queries, content_artifact, review_signals, w, k_list=(5, 10, 20))
        test_results.append({"name": name, "weights": w, "metrics": m})
        print(
            f"  P@5={m['Precision@5']} R@5={m['Recall@5']} NDCG@5={m['NDCG@5']} | "
            f"P@10={m['Precision@10']} R@10={m['Recall@10']} NDCG@10={m['NDCG@10']} Cov@10={m['Coverage@10']} ({m['UniqueItems@10']}/404)"
        )

    # Per-skin-type evaluation for Tuned Hybrid & Skin-Aware Hybrid
    skin_breakdown = {}
    for st in SUPPORTED_SKIN_TYPES + ["Missing"]:
        if st == "Missing":
            sub_q = [q for q in test_queries if pd.isna(q["skin_type"])]
        else:
            sub_q = [q for q in test_queries if str(q["skin_type"]).strip().lower() == st]
        if not sub_q:
            continue
        m_cb = evaluate_queries(sub_q, content_artifact, review_signals, model_configs[0][1], k_list=(10,))
        m_rev = evaluate_queries(sub_q, content_artifact, review_signals, model_configs[1][1], k_list=(10,))
        m_hyb = evaluate_queries(sub_q, content_artifact, review_signals, tuned_weights, k_list=(10,))
        m_sa = evaluate_queries(sub_q, content_artifact, review_signals, skin_aware_weights, k_list=(10,))
        skin_breakdown[st] = {
            "n_queries": len(sub_q),
            "content_only": m_cb,
            "review_only": m_rev,
            "hybrid_tuned": m_hyb,
            "hybrid_skin_aware": m_sa,
        }
        print(
            f"  Skin={st:11s} (n={len(sub_q):5d}): "
            f"CB NDCG@10={m_cb['NDCG@10']:.4f} | Rev NDCG@10={m_rev['NDCG@10']:.4f} | "
            f"Hyb NDCG@10={m_hyb['NDCG@10']:.4f} | SkinHyb NDCG@10={m_sa['NDCG@10']:.4f}"
        )

    # Cold-start verification: check all 404 products, specifically the 0-review products
    cold_mask = ~review_signals["has_reviews"]
    cold_indices = np.where(cold_mask)[0]
    cold_pids = [content_artifact["product_ids"][i] for i in cold_indices]
    orig_zero_rev_pids = sorted(moist_df.loc[moist_df["has_reviews"] == 0, "product_id"].astype(str).tolist())

    # Check if cold-start products get valid finite scores and can surface when queried by their own brand/content neighbors
    # Example: pick a cold-start product (e.g., P481168 Mini The Dewy Skin Cream by Tatcha) and find its closest reviewed neighbor
    cold_surface_checks = []
    sim_mat = content_artifact["similarity_matrix"]
    for c_idx, c_pid in zip(cold_indices, cold_pids):
        c_row = pf_df.iloc[c_idx]
        # Find top reviewed neighbor of this cold-start item
        sims = sim_mat[c_idx].copy()
        sims[c_idx] = -1.0
        # Restrict seed to reviewed items
        reviewed_idxs = np.where(review_signals["has_reviews"])[0]
        best_seed_idx = reviewed_idxs[int(np.argmax(sims[reviewed_idxs]))]
        seed_pid = content_artifact["product_ids"][best_seed_idx]

        # Score all 404 items for a user who liked that seed item (using tuned hybrid)
        scores_hyb = score_candidates_for_user(
            content_artifact, review_signals, [(seed_pid, 1.5)], exclude_pids={seed_pid}, weights=tuned_weights
        )
        rank_hyb = int(np.sum(scores_hyb > scores_hyb[c_idx])) + 1
        scores_cb = score_candidates_for_user(
            content_artifact, review_signals, [(seed_pid, 1.5)], exclude_pids={seed_pid}, weights={"content": 1.0, "review": 0.0, "skin_explicit": 0.0, "skin_cust": 0.0}
        )
        rank_cb = int(np.sum(scores_cb > scores_cb[c_idx])) + 1
        cold_surface_checks.append({
            "cold_product_id": c_pid,
            "product_name": str(c_row["product_name"]),
            "brand_name": str(c_row["brand_name"]),
            "nearest_reviewed_seed": seed_pid,
            "seed_cosine_sim": round(float(sim_mat[c_idx, best_seed_idx]), 4),
            "rank_in_content_model": rank_cb,
            "rank_in_hybrid_model": rank_hyb,
            "hybrid_score_finite": bool(np.isfinite(scores_hyb[c_idx])),
        })

    # Verify all 404 products receive finite scores for a representative skin-type query
    sample_skin_recs = {}
    sample_seed = "P248407"  # Ultra Repair Cream
    for st in SUPPORTED_SKIN_TYPES:
        sc = score_candidates_for_user(
            content_artifact, review_signals, [(sample_seed, 1.5)], skin_type=st, exclude_pids={sample_seed}, weights=skin_aware_weights
        )
        top5_idx = np.argsort(sc)[::-1][:5]
        sample_skin_recs[st] = [
            {
                "product_id": content_artifact["product_ids"][i],
                "product_name": str(pf_df.iloc[i]["product_name"]),
                "brand_name": str(pf_df.iloc[i]["brand_name"]),
                "price_usd": float(pf_df.iloc[i]["price_usd"]),
                "explicit_suitability_for_skin": None if pd.isna(pf_df.iloc[i][f"explicit_suitable_{st}"]) else int(pf_df.iloc[i][f"explicit_suitable_{st}"]),
                "score": round(float(sc[i]), 4),
            }
            for i in top5_idx
        ]

    metadata["test_evaluation"] = {
        "eligible_test_queries": len(test_queries),
        "total_test_holdout_users": len(test_reviews),
        "models": test_results,
        "skin_type_breakdown": skin_breakdown,
        "cold_start_verification": {
            "total_products_scored": len(content_artifact["product_ids"]),
            "zero_review_products_full_data": orig_zero_rev_pids,
            "zero_review_products_train_split": cold_pids,
            "all_cold_start_finite_in_hybrid": all(x["hybrid_score_finite"] for x in cold_surface_checks),
            "cold_start_neighbor_rank_checks": cold_surface_checks,
        },
        "sample_skin_aware_recommendations": sample_skin_recs,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Updated {meta_path} with test evaluation results.")


if __name__ == "__main__":
    main()
