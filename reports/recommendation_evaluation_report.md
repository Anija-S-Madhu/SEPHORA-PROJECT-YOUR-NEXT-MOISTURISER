# Phase 5: Hybrid Recommendation Model & Evaluation Report

**Project:** SEPHORA – Predict Your Next Moisturiser  
**Model Scripts:** `notebooks/phase5_recommendation_model.py`, `notebooks/phase5_evaluation.py`  
**Saved Artifacts:** `models/content_based_model.pkl`, `models/recommendation_metadata.json`  
**Scope:** Offline ML model development, validation weight tuning, and held-out chronological test evaluation (no Flask/frontend built, no raw/Phase 3/Phase 4 files modified).

> **Important Claim Boundary:** This system ranks facial moisturisers based on historical product metadata, ingredient/highlight similarity, and training-split customer review signals. It does **not** predict actual future purchase probabilities and does **not** make medical or dermatological suitability claims.

---

## 1. Reproducible Data Splitting Strategy (Anti-Leakage Design)

Full-data `dataset/processed/features/product_review_features.csv` was **excluded** from model training and evaluation because it aggregates all `214,942` reviews (including held-out test reviews). Instead, `cleaned_reviews.csv` (`214,942` rows across `156,354` unique `author_id`s) was partitioned using a deterministic **chronological within-user split** (`RANDOM_SEED = 42`, sorted by `(author_id, submission_time, product_id)`):

| User Cohort / Split Rule | Authors | Rows / Pairs | Role in Pipeline |
|---|---:|---:|---|
| **Single-product authors (`n_prod == 1`)** | 124,207 | 124,543 raw rows | Retained strictly in `train_reviews` for product review statistics; **excluded** from personalised evaluation (insufficient history) |
| **2-product authors (`n_prod == 2`)** | 21,533 | 21,533 train + 21,533 test | Earliest product in `train_reviews`; latest product in `test_reviews` |
| **3+ product authors (`n_prod >= 3`)** | 10,614 | 26,037 train + 10,614 val + 10,614 test | Earlier products in `train_reviews`; 2nd latest in `val_reviews`; latest in `test_reviews` |
| **Total `train_reviews`** | 156,354 | **172,113 rows** | **Sole source** for computing training review features (`compute_product_review_features`) |
| **Validation holdout (`val_reviews`)** | 10,614 | **10,614** (`8,393` eligible positive queries) | Used exclusively for tuning hybrid weights (requires `val` rating ≥ 4 and ≥ 1 positive train item) |
| **Test holdout (`test_reviews`)** | 32,147 | **32,147** (`23,962` eligible positive queries) | Untouched until final evaluation (requires `test` rating ≥ 4 and ≥ 1 positive train item) |

- **Zero User-Item Overlap:** Within multi-product users, `(author_id, product_id)` pairs were deduplicated chronologically so no product reviewed in a user's `val` or `test` split ever appears in their `train_reviews`, and already-seen training items are excluded when ranking next-moisturiser candidates.
- **Train-Split Product Coverage:** Out of the **404** facial moisturisers, **394** had ≥ 1 review in `train_reviews` and **10** had `0` training reviews (`9` globally zero-review cold-start products plus `P501585`, whose only review(s) fell into a held-out split).

---

## 2. Model Architecture

### 2.1 Content-Based Component (`models/content_based_model.pkl`)
Built strictly from `dataset/processed/features/product_features.csv` (`404 × 102`, zero review leakage) as an L2-normalized multi-block sparse representation (`404 × 7,585`) scored by **cosine similarity**:
1. **Product Content TF-IDF** (`weight = 1.0`): 1–2 gram `TfidfVectorizer` (`sublinear_tf=True`, `min_df=2`, `max_features=5000`) on `content_text` (brand, product name, category, highlights, ingredients).
2. **Ingredient TF-IDF** (`weight = 1.2`): Unigram `TfidfVectorizer` on atomic normalized INCI tokens (`ingredients_text_for_tfidf`).
3. **Highlights & Explicit Skin Suitability** (`weight = 0.9`): 26 `hl_*` highlight indicators, `is_night_cream`, and 4 explicit `"Best for ... Skin"` indicators (`explicit_suitable_{dry,oily,combination,normal}`).
4. **Frequent Ingredients & Active Families** (`weight = 0.8`): Top-25 ingredient binary indicators + 10 active-family indicators (`hyaluronic`, `niacinamide`, `ceramide`, `squalane`, `peptides`, `vitamin_c`, `aha_bha`, `retinoid`, `fragrance_parfum`, `silicones`).
5. **Scaled Price Vector** (`weight = 0.35`): Min-max scaled `price_usd` and scaled `log_price_usd`.

For a user with training history, positive training products (`rating >= 4`, weighted `1.0` for 4★ and `1.5` for 5★) produce a weighted-average cosine similarity profile, with a mild similarity penalty (`0.15 × mean_sim`) for explicitly disliked (`rating <= 2`) training products.

### 2.2 Training-Only Review Signal Component
Computed strictly from `train_reviews` (`172,113` rows) via `phase4_feature_engineering.compute_product_review_features`:
- **Bayesian-smoothed average rating** (`m = 20.0`, training global mean `4.3264`), normalized to `[0, 1]` (**45%** of `review_quality`).
- **Log review count** (`ln(1 + review_count)` normalized to `[0, 1]`) (**25%** of `review_quality`).
- **Recommendation percentage** (strictly over non-null `is_recommended`, global train mean `85.05%`) (**15%** of `review_quality`).
- **Review sentiment score** (deterministic lexicon + negation score on `review_text_clean`, normalized to `[0, 1]`) (**15%** of `review_quality`).
- **Customer-reported skin-type evidence (`cust_skin_signals`):** For each of `dry`, `oily`, `combination`, `normal`, Bayesian-smoothed skin-type rating (`m = 10` toward the product's own training rating) + skin-type `is_recommended` %. Clearly separated from explicit Sephora product suitability badges (`explicit_suitable_*`).
- **Missingness Policy:** Cold-start products (`review_count == 0`) keep `NaN` for all review/sentiment/recommendation metrics—no ratings are invented.

### 2.3 Hybrid Ranking & Validation Tuning
Hybrid scoring combines available components with availability-aware renormalization:
$$\text{Score}(u, j) = \frac{w_c \cdot \text{ContentSim}(u, j) + w_r \cdot \text{ReviewQual}(j) + w_{se} \cdot \text{ExplicitSkinFit}(s_u, j) + w_{sc} \cdot \text{CustSkinEvidence}(s_u, j)}{\sum_{k \in \text{non-NaN}(j, s_u)} w_k}$$

Grid search across **8,393** eligible validation queries (`val_reviews`, maximizing `NDCG@10`):
- **Content-Only Baseline (`w_c=1.0`):** `NDCG@10 = 0.18224`, `Recall@10 = 0.21875`, `Coverage@10 = 0.9777` (`395/404`)
- **Review/Popularity Baseline (`w_r=1.0`):** `NDCG@10 = 0.08731`, `Recall@10 = 0.15811`, `Coverage@10 = 0.0446` (`18/404`)
- **Best Tuned Hybrid (`w_c=0.45, w_r=0.55, w_se=0.0, w_sc=0.0`):** **`NDCG@10 = 0.21029`**, **`Recall@10 = 0.28047`**, **`Coverage@10 = 0.6584`** (`266/404`)
- **Skin-Aware Runner-Up (`w_c=0.40, w_r=0.55, w_se=0.0, w_sc=0.05`):** `NDCG@10 = 0.20954`, `Recall@10 = 0.27797`, `Coverage@10 = 0.6188` (`250/404`)

---

## 3. Held-Out Test Evaluation Results (`n = 23,962` Eligible Queries)

Because each test user has **1** held-out positive item (`rating >= 4`), `Precision@K` equals `Recall@K / K` (maximum possible `Precision@5 = 0.20`, `Precision@10 = 0.10`, `Precision@20 = 0.05`).

### 3.1 Overall Model Comparison

| Model | `P@5` | `R@5` | `NDCG@5` | `Cov@5` | `P@10` | `R@10` | `NDCG@10` | `Cov@10` | `P@20` | `R@20` | `NDCG@20` | `Cov@20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Content-Based Model** (`1.0, 0, 0, 0`) | 0.05505 | 0.27527 | 0.25616 | 0.9653 (390) | 0.02947 | 0.29472 | 0.26250 | **0.9901 (400)** | 0.01613 | 0.32264 | 0.26951 | **1.0000 (404)** |
| **Review/Popularity Baseline** (`0, 1.0, 0, 0`) | 0.01958 | 0.09791 | 0.05691 | 0.0297 (12) | 0.01665 | 0.16647 | 0.08028 | 0.0446 (18) | 0.01164 | 0.23279 | 0.09731 | 0.0718 (29) |
| **Hybrid (Validation-Tuned)** (`0.45, 0.55, 0, 0`) | 0.05904 | 0.29518 | 0.26616 | 0.6485 (262) | **0.03395** | **0.33950** | **0.28037** | 0.7054 (285) | **0.02003** | **0.40068** | **0.29583** | 0.7525 (304) |
| **Hybrid (Skin-Aware Ref.)** (`0.42, 0.50, 0.03, 0.05`) | **0.05914** | **0.29568** | **0.26653** | 0.6485 (262) | 0.03352 | 0.33516 | 0.27940 | 0.7054 (285) | 0.01903 | 0.38069 | 0.29078 | 0.7624 (308) |

**Key Takeaways:**
- The **Validation-Tuned Hybrid Model** outperforms both components on ranking accuracy: **+6.81%** relative `NDCG@10` (`0.28037` vs `0.26250`) and **+15.19%** relative `Recall@10` (`0.33950` vs `0.29472`) over Content-Based, and **+249.2%** relative `NDCG@10` (`0.28037` vs `0.08028`) over Review/Popularity-Only.
- It maintains strong catalog diversity (**70.54% Coverage@10**, `285/404` products) compared to the severe popularity trap of the Review/Popularity baseline (**4.46% Coverage@10**, recommending only `18` bestsellers).

### 3.2 Performance Stratified by Customer Skin Type (`@10` on Test Split)

| Skin Type | Queries (`n`) | Content `NDCG@10` | Review `NDCG@10` | Tuned Hybrid `NDCG@10` | Tuned Hybrid `R@10` | Skin-Aware Hybrid `NDCG@10` | Skin-Aware `R@10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dry` | 5,009 | 0.26878 | 0.08553 | 0.29283 | 0.35676 | **0.29438** | 0.35676 |
| `oily` | 2,377 | 0.25953 | 0.07227 | **0.26820** | 0.31931 | 0.26004 | **0.32183** |
| `combination` | 12,791 | 0.25727 | 0.07939 | **0.27398** | **0.33172** | 0.27322 | 0.32546 |
| `normal` | 3,130 | 0.25318 | 0.07950 | **0.27498** | **0.33866** | 0.27444 | 0.32939 |
| `Missing` | 655 | 0.37199 | 0.09040 | **0.37986** | **0.43664** | 0.37926 | 0.43511 |

---

## 4. Cold-Start Handling Verification

- All **404** moisturiser products receive finite, valid scores under both the Content-Based and Hybrid models (`all_cold_start_finite_in_hybrid = True`).
- For the **10** products with `0` training reviews (`9` globally unreviewed products: `P468407`, `P474858`, `P477811`, `P481168`, `P503998`, `P504011`, `P504674`, `P504698`, `P505335`, plus `P501585`), `review_quality` and `cust_skin_signals` remain `NaN`. In the Hybrid model, weights renormalize automatically onto non-missing product metadata (`content` + `explicit_skin_suitability` if applicable).
- **Neighbor Surface Verification:** When queried by their closest reviewed product neighbor, cold-start products with strong formulation/brand alignment rank **#1** in both Content-Based and Hybrid models without any fabricated ratings:
  - `P481168` (*Mini The Dewy Skin Cream*, Tatcha) paired with `P441101` (`sim = 0.9961`) -> **Rank #1** in Content, **Rank #1** in Hybrid.
  - `P468407` (*Vital Perfection Uplifting and Firming Day Cream SPF 30*, Shiseido) paired with `P457854` (`sim = 0.9941`) -> **Rank #1** in Content, **Rank #1** in Hybrid.
  - `P501585` (*Super Restorative Anti-Aging Night Moisturizer*, Clarins) paired with `P501566` (`sim = 0.9932`) -> **Rank #1** in Content, **Rank #1** in Hybrid.
  - `P504674` (*Even Better Brightening Moisturizer SPF 20*, CLINIQUE) paired with `P468351` (`sim = 0.7864`) -> **Rank #1** in Content, **Rank #1** in Hybrid.

---

## 5. Limitations & Evaluation Weaknesses (Reported Transparently)

1. **Why `skin_explicit` and `skin_cust` Tuned to `0.0` in Global Validation:** Adding separate scalar skin-type weights slightly lowered global `NDCG@10` (`0.21029` vs `0.20954` on val; `0.28037` vs `0.27940` on test), except for `dry` skin (`0.29438` vs `0.29283`). Two structural reasons explain this: (a) `content_based_model.pkl` already encodes `explicit_suitable_*` and `hl_*` inside View B, and (b) Sephora reviewers frequently purchase popular moisturisers across skin types regardless of `"Best for ..."` badges (`219/404` products lack explicit tags, and only `63` are tagged for `oily`). Nevertheless, keeping the **Skin-Aware Reference** weights (`0.42 / 0.50 / 0.03 / 0.05`) documented is valuable when a user has no prior product history and explicitly filters/queries by skin type.
2. **Cold-Start Disadvantage Against High-Popularity Items:** When a cold-start product has moderate cosine similarity (`~0.35–0.49`) to a seed item (e.g., `P503998`, `P477811`, `P474858`), renormalizing weights means its hybrid score equals its raw cosine similarity (`0.35–0.49`), which can be outranked by popular reviewed items whose `review_quality` (`~0.75–0.90`) boosts their hybrid score (`rank 228–393` in hybrid vs `rank 1–6` in content-only).
3. **Single Held-Out Item & Same-Day Tie Breaking:** `Precision@K` is bounded by `1/K` because each test query has 1 held-out positive item. Additionally, `8,510` of `32,147` multi-product users submitted reviews on the same `submission_time` date, where chronological tie-breaking relied deterministically on `product_id`.
4. **Offline Review Proxy ≠ Future Purchase:** Evaluating against held-out Sephora reviews measures alignment with historical *reviewed and liked* products, not true future conversion or unobserved satisfaction on unreviewed items.
5. **Single-Review User Exclusion in Evaluation:** `124,207` single-product users (`79.4%` of authors) contribute to training review statistics but cannot be evaluated for personalised history-based ranking.
6. **Ingredient & Metadata Gaps:** `5` moisturisers lack `ingredients` and `58` lack `highlights`, limiting their content-based representations to brand, product name, category, and price.

---

## 6. Post-Phase 5 Audit Verification Notes

- **Test Query Count Reconciliation (`23,962` Verified):** All three canonical artifacts (`notebooks/phase5_evaluation.py`, `models/recommendation_metadata.json`, and this report) agree on **`23,962`** eligible held-out test queries. An earlier pre-split exploratory check (`23,959`) differed by 3 authors (`1182302059`, `1376344622`, `1457812740`) who reviewed the same training product twice with declining ratings (`4→1`, `4→3`, `5→3`); because `create_chronological_split` preserves all raw reviews of assigned `train` `(author_id, product_id)` pairs in `train_reviews`, those 3 authors retain a positive training signal while keeping zero `(author_id, product_id)` overlap across `train`, `val`, and `test`.
- **History-Free New User Pathway:** For a new user with no prior review history (`liked_pids_weights = []`), the **Validation-Tuned Hybrid** (`w_se = 0.0, w_sc = 0.0`) falls back to global `review_quality` ranking (identical across skin types), whereas the **Skin-Aware Reference** (`0.42 / 0.50 / 0.03 / 0.05`) produces distinct skin-specific rankings across `dry`, `oily`, `combination`, and `normal` even with zero review history.

