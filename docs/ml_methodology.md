# Machine Learning Methodology & Evaluation Documentation

**Project:** SEPHORA – Predict Your Next Moisturiser (*"Care That Feels Like You."*)  
**Primary Sources of Truth:** `models/content_based_model.pkl`, `models/recommendation_metadata.json`, `notebooks/phase4_feature_engineering.py`, `notebooks/phase5_recommendation_model.py`, `notebooks/phase5_evaluation.py`, `backend/recommendation_service.py`, `reports/recommendation_evaluation_report.md`, `reports/final_end_to_end_qa_report.md`

> **Scope & Transparency Boundary:** This project implements a multi-block **TF-IDF + Cosine Similarity Content-Based** and **Bayesian Review-Weighted Hybrid Recommendation System**. No tree-based classifiers (e.g., Random Forest, XGBoost), deep neural networks, or latent-factor collaborative filtering models were trained or deployed. The system ranks moisturisers based on historical product metadata, normalised INCI ingredients, and training-split customer review signals; it does **not** predict causal future purchase probability and does **not** make medical or dermatological suitability claims. All INR (`₹`) prices are fixed illustrative estimates converted from USD (`1 USD = ₹85.00`), not live exchange rates or verified Indian retail prices.

---

## Table of Contents

1. [Introduction to the Recommendation Problem](#1-introduction-to-the-recommendation-problem)
2. [Why a Recommendation System Was Selected](#2-why-a-recommendation-system-was-selected)
3. [Dataset Used for Model Development](#3-dataset-used-for-model-development)
4. [Data Preprocessing](#4-data-preprocessing)
5. [Feature Engineering](#5-feature-engineering)
6. [TF-IDF and Its Role in the Project](#6-tf-idf-and-its-role-in-the-project)
7. [Cosine Similarity and Its Mathematical Formula](#7-cosine-similarity-and-its-mathematical-formula)
8. [Content-Based Recommendation Approach](#8-content-based-recommendation-approach)
9. [Hybrid Recommendation Methodology](#9-hybrid-recommendation-methodology)
10. [Hybrid Scoring Formula and Actual Weights](#10-hybrid-scoring-formula-and-actual-weights)
11. [Chronological Train-Validation-Test Split](#11-chronological-train-validation-test-split)
12. [Data Leakage Prevention](#12-data-leakage-prevention)
13. [Cold-Start Product Handling](#13-cold-start-product-handling)
14. [Model Evaluation Methodology](#14-model-evaluation-methodology)
15. [Precision@K, Recall@K, NDCG@K and Coverage@K Explanations](#15-precisionk-recallk-ndcgk-and-coveragek-explanations)
16. [Actual Evaluation Results](#16-actual-evaluation-results)
17. [Strengths and Limitations](#17-strengths-and-limitations)
18. [Possible Future Improvements](#18-possible-future-improvements)

---

## 1. Introduction to the Recommendation Problem

Choosing an appropriate facial moisturiser is a multi-constraint personalisation problem. Across Sephora's moisturiser catalogue (**404** facial moisturisers spanning **92** brands and **2,574** unique normalised INCI ingredients), shoppers must simultaneously balance:

- **Formulation chemistry:** Desired active families (e.g., Hyaluronic Acid, Niacinamide, Ceramides) alongside ingredients to avoid (e.g., Fragrance, Parabens, Silicones).
- **Skin profile compatibility:** Dry, Oily, Combination, and Normal skin needs—where brand-stated suitability badges are incomplete (`185` tagged vs. `219` untagged).
- **Budget constraints:** Prices span `₹679.15` to `₹34,000.00` (USD `$7.99 – $400.00` at the fixed illustrative rate `1 USD = ₹85.00`).
- **Social proof vs. long-tail discovery:** Popular items accumulate thousands of reviews while newer or niche formulations (**9** cold-start launches) have zero review history.

Formally, given a candidate set of facial moisturisers $I$ ($|I| = 404$), optional historical liked products $H_u^+$, optional skin type $s_u \in \{\text{dry}, \text{oily}, \text{combination}, \text{normal}\}$, optional preferred/avoided ingredients, and INR budget bounds $[B_{\min}, B_{\max}]$, the task is to produce a personalized ordering over eligible candidates $j \in I_{\text{eligible}}$ that surfaces formulations aligned with both chemical content and verified customer satisfaction.

---

## 2. Why a Recommendation System Was Selected

Standard e-commerce search or supervised classification alone fails this problem for three structural reasons:

| Alternative Approach | Why It Was Insufficient Here | How Our Hybrid Recommender Solves It |
|---|---|---|
| **Static Keyword / Category Filtering** | Returns unsorted lists and cannot measure formulation similarity when two creams use different phrasing (e.g., *Sodium Hyaluronate* vs. *Hyaluronic Acid*). | Uses multi-block TF-IDF + Cosine Similarity over atomic INCI ingredients and full product descriptions. |
| **Global Popularity / Rating Sorting** | Creates a severe popularity trap—recommending only **18** bestsellers at `@10` (**4.46%** catalog coverage) while ignoring user taste and burying niche or cold-start products. | Balances content relevance (`45%`) with Bayesian review quality (`55%`), expanding `@10` catalog coverage to **285 products (70.54%)**. |
| **Pure Supervised Tabular / Deep Models** | **79.4%** of users (`124,207` of `156,354` authors) reviewed only a single moisturiser, making dense collaborative matrix factorization or supervised classifiers brittle for first-time visitors without interaction logs. | Content representations work natively from `1` liked seed item or even `0` history (via the Skin-Aware pathway + preferred-ingredient TF-IDF matching). |

---

## 3. Dataset Used for Model Development

All model training and evaluation artefacts derive from the unmodified Sephora Products and Skincare Reviews dataset located in `dataset/raw/`:

| Dataset Layer | File(s) | Exact Record Count | Key Verified Statistics |
|---|---|---:|---|
| **Raw Products** | `dataset/raw/product_info.csv` | **8,494** products | Full Sephora multi-category catalog (stored read-only). |
| **Raw Customer Reviews** | `reviews_0-250.csv`, `reviews_250-500.csv`, `reviews_500-750.csv`, `reviews_750-1250.csv`, `reviews_1250-end.csv` | **1,094,411** rows | Streamed in `100,000`-row chunks during Phase 3 preprocessing. |
| **Scoped Moisturisers** | `dataset/processed/moisturisers.csv` | **404** products (`34` cols) | `primary_category = Skincare`, `secondary_category = Moisturizers`, `tertiary_category` in `Moisturizers` (`386`), `Night Creams` (`17`), plus `P505209` (`1` missing tertiary). |
| **Cleaned Reviews** | `dataset/processed/cleaned_reviews.csv` | **214,942** rows (`23` cols) | Joined on `product_id` across **156,354** unique `author_id`s and **395** reviewed moisturisers (**9** cold-start products have `0` reviews). |
| **Excluded Categories** | — | **147** products excluded | Face Oils (`66`), Mists & Essences (`67`), Decollete & Neck Creams (`10`), BB & CC Creams (`4`). |

---

## 4. Data Preprocessing

Phase 3 preprocessing (`dataset/processed/preprocessing_report.md`) prepared leak-free, schema-verified data without deleting legitimate records or fabricating missing values:

1. **String Identifier Preservation:** Forced `product_id`, `brand_id`, and `author_id` to explicit string types (`string` dtype) to prevent numeric coercion errors.
2. **Duplicate Review Removal:** Removed **97** re-scraped duplicate review rows based on review identifiers and text content, yielding **214,942** unique review records.
3. **Honest Missingness Policy:** Preserved missing `rating`, `helpfulness`, `skin_type`, `ingredients`, and `highlights` as `NaN` / `<NA>` instead of imputing `0`. Within `cleaned_reviews.csv`, customer skin types span `combination` (**50.08%**), `dry` (**19.34%**), `normal` (**12.20%**), `oily` (**10.21%**), and missing (**8.17%**).
4. **INCI & Text Cleaning:** Normalized ingredient strings into pipe-delimited tokens (`ingredients_normalized`), unified water variants (`water`, `aqua`, `eau`) to canonical `water (aqua/eau)`, cleaned `highlights_clean`, and generated NLP-ready `review_text_clean`.
5. **Illustrative INR Price Column:** Preserved original `price_usd` (`$7.99 – $400.00`) and computed `price_inr` (`₹679.15 – ₹34,000.00`, median `₹5,015.00`, mean `₹6,520.69`) using `USD_TO_INR_RATE = 85.0` (fixed illustrative estimate).

---

## 5. Feature Engineering

Implemented reproducibly in `notebooks/phase4_feature_engineering.py` (`dataset/processed/features/feature_engineering_report.md`):

### 5.1 Intrinsic Product Features (`product_features.csv` — `404 × 102`)
Strictly excludes customer `rating`, `reviews`, `loves_count`, and review summaries so content representations remain 100% independent of evaluation targets:
- **Identifiers & Categories (14 cols):** `product_id`, `product_name`, `brand_id`, `brand_name`, categories, `is_night_cream` (`17` products), merchandising flags.
- **Price & Size Metrics (13 cols):** `price_usd`, `price_inr`, `log_price_usd` ($\ln(1 + \text{price\_usd})$), `price_usd_zscore`, `price_usd_minmax`, quartile `price_tier`, skincare/moisturiser price percentiles, parsed `size_ml_approx`, and `price_per_ml_{usd,inr}` (`5` missing `size` preserved).
- **Ingredient Features (40 cols):**
  - `has_ingredients` (`399` present, `5` missing), `ingredient_count` (mean `43.82`, median `43.0`, range `9–103`).
  - `25` binary indicators (`ing_<name>`) for the most frequent cosmetic ingredients (`glycerin`, `water_aqua_eau`, `phenoxyethanol`, `sodium_hyaluronate`, `dimethicone`, `squalane`, etc.).
  - `10` active/formulation family indicators (`ing_family_*`): `hyaluronic`, `niacinamide`, `ceramide`, `squalane`, `peptides`, `vitamin_c`, `aha_bha`, `retinoid`, `fragrance_parfum`, `silicones`.
- **Highlights & Explicit Skin Suitability (35 cols):** `26` `hl_*` highlight tags (`346` present, `58` missing), combined `content_text`, and **`explicit_suitable_{dry,oily,combination,normal}`** derived *strictly* from Sephora `"Best for ... Skin"` badges (**185** tagged products: Dry `121`, Oily `63`, Combination `136`, Normal `112`; **219** untagged products preserved as `<NA>`).

### 5.2 Ingredient Vocabulary (`ingredient_vocabulary.csv` — `2,574 × 7`)
Catalogues all **2,574** normalized INCI tokens across the `399` ingredient-bearing products, recording `product_count`, `product_share_pct`, underscore-formatted `tfidf_token`, and smooth IDF (`ln((1 + 399) / (1 + product_count)) + 1`).

### 5.3 Leak-Safe Review Aggregator (`compute_product_review_features`)
Although `product_review_features.csv` (`404 × 48`) summarizes all `214,942` reviews (and is used by the read-only catalog inspection endpoints once deployed), **Phase 5 excludes the full-data CSV** and calls `compute_product_review_features(train_reviews, moist_df)` strictly on `train_reviews` inside each split. Lexicon review sentiment (`avg_sentiment_score`) showed a verified Pearson correlation of **`r = 0.4811`** against star ratings across `214,741` text reviews.

---

## 6. TF-IDF and Its Role in the Project

### Intuitive Explanation
In skincare text and INCI labels, generic words like *"cream"*, *"moisturiser"*, or ubiquitous base ingredients like *"water"* and *"glycerin"* appear in nearly every product, so matching on them adds little signal. **TF-IDF (Term Frequency – Inverse Document Frequency)** weights each word or ingredient higher when it is important to a specific formulation (*Term Frequency*) and rarer across the broader catalogue (*Inverse Document Frequency*).

### Mathematical Definition (Implemented Settings)
Both `TfidfVectorizer` instances in `notebooks/phase5_recommendation_model.py` set `sublinear_tf=True` and scikit-learn's smooth IDF:

$$\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln(\text{tf}_{t, d}) & \text{if } \text{tf}_{t, d} > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

$$\text{TF-IDF}(t, d) = \text{tf}_{\text{sub}}(t, d) \cdot \text{idf}(t)$$

where $N = 404$ moisturisers and $\text{df}(t)$ is the number of products containing term $t$.

### Two Roles in This Project
1. **Model Building (`models/content_based_model.pkl`):**
   - `content_tfidf_vectorizer`: `ngram_range=(1, 2)`, `min_df=2`, `max_features=5000`, `sublinear_tf=True` over `content_text` $\rightarrow$ **`4,989`** retained vocabulary terms.
   - `ingredient_tfidf_vectorizer`: `token_pattern=r"\S+"`, `ngram_range=(1, 1)`, `min_df=1`, `sublinear_tf=True` over space-joined atomic `ingredients_text_for_tfidf` $\rightarrow$ **`2,528`** atomic INCI tokens. Keeping `min_df=1` preserves rare hero actives and botanical extracts.
2. **Runtime Preferred-Ingredient Scoring (`backend/recommendation_service.py`):**
   - At inference time (`_compute_preferred_ingredient_scores`), user-requested ingredients (expanded through `INGREDIENT_SYNONYMS` and `ingredient_vocabulary.csv`, e.g., mapping *"Hyaluronic Acid"* to `sodium_hyaluronate`) are transformed using the saved `ingredient_tfidf_vectorizer` and scored against all `404` products.

---

## 7. Cosine Similarity and Its Mathematical Formula

### Intuitive Explanation
Cosine similarity measures how similar the **direction** of two product feature vectors is in high-dimensional space, regardless of whether one product happens to have a longer ingredient list or description than another. A score of `1.0` indicates identical normalized feature profiles, while `0.0` indicates no shared non-negative features.

### Mathematical Formula
Given two product vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^{7585}$:

$$\text{CosineSim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} = \frac{\sum_{d=1}^{7585} u_d v_d}{\sqrt{\sum_{d=1}^{7585} u_d^2} \sqrt{\sum_{d=1}^{7585} v_d^2}}$$

Because every row of `feature_matrix` (`404 × 7,585`) is L2-normalized ($\|\mathbf{x}_i\|_2 = 1$), pairwise similarity reduces efficiently to a sparse dot product:

$$\mathbf{S}_{ij} = \mathbf{x}_i \cdot \mathbf{x}_j \in [0, 1]$$

stored in `models/content_based_model.pkl` as `similarity_matrix` (`404 × 404`, `float32`, with diagonal set to `1.0`).

---

## 8. Content-Based Recommendation Approach

Built in `build_content_based_model()` strictly from `product_features.csv` (`zero` review leakage). Each of the 404 products is represented by concatenating **five L2-normalized feature blocks**, weighted to emphasize active formulation chemistry without ignoring marketing claims or price positioning:

| Block # | Feature Block Name | Column Count | Block Weight ($w_b$) | Normalized Contents |
|---|---|---:|---:|---|
| 1 | `content_tfidf` | **4,989** | **1.00** | 1–2 gram TF-IDF over brand, name, category, highlights, and ingredients |
| 2 | `ingredient_tfidf` | **2,528** | **1.20** | Unigram atomic normalized INCI ingredient tokens |
| 3 | `highlights_suitability` | **27 + 4 = 31** | **0.90** | `26` `hl_*` tags, `is_night_cream`, and `4` `explicit_suitable_*` indicators |
| 4 | `actives_ingredients` | **35** | **0.80** | `25` top frequent ingredient indicators + `10` active family indicators |
| 5 | `price` | **2** | **0.35** | Min-max scaled `price_usd` (`price_usd_minmax`) + min-max scaled `log_price_usd` |
| **Total** | **Combined Sparse Matrix** | **7,585** | Final L2-Norm | `404 × 7,585` CSR matrix (**64,386** non-zero entries) |

### Generating Content Scores for a User
- **Offline Evaluation (`notebooks/phase5_recommendation_model.py`):** For a user's positively rated training products ($r_{ui} \ge 4$, weighted $1.0$ for `4★` and $1.5$ for `5★`), content similarity is a weighted average across `similarity_matrix`, optionally penalized by disliked training items ($r_{ui} \le 2$):
  $$\text{ContentSim}(u, j) = \operatorname{clip}\!\left(\frac{\sum_{i \in H_u^+} \alpha_{ui} \mathbf{S}_{ij}}{\sum_{i \in H_u^+} \alpha_{ui}} - 0.15 \cdot \frac{1}{|H_u^-|} \sum_{d \in H_u^-} \mathbf{S}_{dj},\; 0,\; 1\right)$$
- **Live Flask Backend (`backend/recommendation_service.py`):**
  - **Existing User (`liked_products` non-empty):** Averages `similarity_matrix[liked_indices, :]` across the user's selected seed moisturisers. Also powers item-to-item lookup on `GET /api/products/<product_id>/similar`.
  - **New User (`liked_products` empty):** Uses preferred-ingredient relevance (`60%` normalized synonym/exact INCI hit ratio + `40%` clamped `ingredient_tfidf_vectorizer` cosine similarity) as `content_scores` (or `0.0` if no preferred ingredients are specified).

---

## 9. Hybrid Recommendation Methodology

Content-only matching treats a weakly reviewed item identically to a moisturizer consistently praised by customers, whereas review-only ranking ignores formulation fit and excludes cold-start items. Our hybrid architecture combines:

1. **Content Relevance (`ContentSim`):** Formulation chemistry, highlights, explicit skin tags, and price proximity.
2. **Training Review Quality (`ReviewQual`):** Composite signal built strictly from `train_reviews` (`Bayesian rating + log popularity + recommendation % + review sentiment`).
3. **Explicit Brand Skin Suitability (`ExplicitSkinFit`):** Binary `1.0` / `0.0` (or `NaN` if untagged across `219` SKUs) strictly from Sephora `"Best for ... Skin"` badges.
4. **Customer-Reported Skin-Type Evidence (`CustSkinEvidence`):** Bayesian-smoothed rating and recommendation percentage computed from reviewers reporting the user's target skin type (`dry`, `oily`, `combination`, `normal`), kept strictly distinct from Sephora's explicit badges.

### Implemented Workflows vs. Reference / Baseline Configurations

| Configuration Name | Role / Status | Weight Vector `(w_c, w_r, w_se, w_sc)` | Where Used |
|---|---|---|---|
| **Validation-Tuned Hybrid** | **Implemented Production Model (Existing Users)** | `(0.45, 0.55, 0.00, 0.00)` | Selected by grid search on `val_reviews`; used by `RecommendationService` when `liked_products` is non-empty (`tuned_hybrid_weights`). |
| **Skin-Aware Reference Hybrid** | **Implemented Production Model (New Users)** | `(0.42, 0.50, 0.03, 0.05)` | Evaluated alongside tuned hybrid in Phase 5; used by `RecommendationService` when `liked_products` is empty so new users receive distinct skin-type-aware rankings. |
| **Content-Based Model** | **Evaluation Component Baseline** | `(1.00, 0.00, 0.00, 0.00)` | Offline ablation benchmark + item-to-item `GET /api/products/<id>/similar`. |
| **Review / Popularity Baseline** | **Evaluation Non-Personalised Baseline** | `(0.00, 1.00, 0.00, 0.00)` | Offline benchmark demonstrating popularity bias (`-1.0` for zero-review items). |
| **Validation Grid Candidates** | **Experimental Hyperparameter Search** | `w_c, w_r in [0.25..0.65]` | Explored systematically on `8,393` validation queries; top runner-up `(0.40, 0.55, 0.00, 0.05)` achieved `NDCG@10 = 0.20954` on val. |

---

## 10. Hybrid Scoring Formula and Actual Weights

### 10.1 Training Review Quality Formula (`ReviewQual`)
For each reviewed product $j$ (`has_reviews == True`):

1. **Bayesian-Smoothed Rating ($m = 20.0$, $\mu_{\text{train}} = 4.3264$):**
   $$\tilde{r}_j = \frac{20.0 \cdot 4.3264 + n_j \cdot \bar{r}_j}{20.0 + n_j}, \qquad r_j^{\text{norm}} = \frac{\tilde{r}_j - 1}{4} \in [0, 1]$$
   *(Offline Phase 5 uses the review-level mean `4.3264` from `train_reviews`; at startup, `backend/model_loader.py` reproduces the identical Bayesian formula weighted over `product_review_features.csv` counts.)*
2. **Normalized Log Review Count:** $p_j^{\text{norm}} = \frac{\ln(1 + n_j)}{\max_k \ln(1 + n_k)}$
3. **Normalized Recommendation %:** $q_j^{\text{norm}} = \frac{\text{rec\_pct}_j}{100}$ (`NaN` if all reviews lack `is_recommended`)
4. **Normalized Lexicon Sentiment:** $s_j^{\text{norm}} = \frac{\text{avg\_sentiment}_j + 1}{2} \in [0, 1]$ (`NaN` if absent)

These combine using weights **`0.45 / 0.25 / 0.15 / 0.15`** renormalized over non-`NaN` review sub-signals (`ReviewQual_j = NaN` if `review_count == 0`).

### 10.2 Customer Skin-Type Evidence (`CustSkinEvidence`)
For skin type $s \in \{\text{dry}, \text{oily}, \text{combination}, \text{normal}\}$ and reviewed product $j$ with skin-specific count $n_{j,s} > 0$:

$$\tilde{r}_{j,s} = \frac{10.0 \cdot \bar{r}_j + n_{j,s} \cdot \bar{r}_{j,s}}{10.0 + n_{j,s}}, \qquad \text{CustSkinEvidence}(s, j) = 0.7 \cdot \left(\frac{\tilde{r}_{j,s} - 1}{4}\right) + 0.3 \cdot \left(\frac{\text{rec\_pct}_{j,s}}{100}\right)$$

*(or just the smoothed rating term if `rec_pct` for that skin type is `NaN`; `NaN` overall if $n_{j,s} = 0$).*

### 10.3 Availability-Aware Hybrid Combination
To prevent missing review or suitability signals from penalizing or fabricating scores for cold-start or untagged products, the hybrid numerator and denominator include **only non-`NaN` components** for candidate $j$:

$$\text{HybridScore}(u, j) = \frac{w_c \cdot \text{ContentSim}(u, j) + \mathbb{1}_{\text{rev}}(j)\, w_r \cdot \text{ReviewQual}(j) + \mathbb{1}_{\text{es}}(s_u, j)\, w_{se} \cdot \text{ExplicitSkinFit}(s_u, j) + \mathbb{1}_{\text{cs}}(s_u, j)\, w_{sc} \cdot \text{CustSkinEvidence}(s_u, j)}{w_c + \mathbb{1}_{\text{rev}}(j)\, w_r + \mathbb{1}_{\text{es}}(s_u, j)\, w_{se} + \mathbb{1}_{\text{cs}}(s_u, j)\, w_{sc}}$$

### 10.4 Runtime Serving Enhancements (`backend/recommendation_service.py`)
1. **Existing User + Preferred Ingredients:** When an existing user provides both `liked_products` and `preferred_ingredients`, runtime scoring blends:
   $$\text{FinalScore}(u, j) = 0.80 \cdot \text{HybridScore}(u, j) + 0.20 \cdot \text{PrefIngredientScore}(u, j)$$
2. **Hard Eligibility Constraints Applied Before Sorting:**
   - **Budget Filter:** Requires `min_budget <= price_inr <= max_budget`.
   - **Avoided-Ingredient Guard:** Excludes any product matching `avoid_ingredients` via normalized INCI tokens + `INGREDIENT_SYNONYMS`, and conservatively excludes all `5` products lacking ingredient lists (`has_ingredients == False`) whenever `avoid_ingredients` is non-empty so unknown formulations are never falsely marketed as "free of" an avoided ingredient.
   - **Seed Exclusion:** Excludes `liked_products` already selected by the user.

---

## 11. Chronological Train-Validation-Test Split

Implemented deterministically (`RANDOM_SEED = 42`) in `create_chronological_split()` (`notebooks/phase5_recommendation_model.py`):

1. Reviews are sorted by `(author_id, submission_time, product_id)` (`mergesort` tie-breaker).
2. Repeated reviews by the same author for the same `product_id` are grouped by `(author_id, product_id)` keeping the chronologically latest timestamp for split assignment, ensuring no user-item pair ever spans splits.
3. Cohort partitioning rules:

| Cohort / Split | Unique Authors | Row Count | Eligible Positive Queries (`rating >= 4` & `>= 1` positive train seed) | Split Assignment Rule |
|---|---:|---:|---:|---|
| **Single-product authors (`n_prod == 1`)** | 124,207 | 124,543 | Excluded from eval | 100% retained in `train_reviews` for aggregate product signals; insufficient history for next-item evaluation. |
| **2-product authors (`n_prod == 2`)** | 21,533 | 21,533 train + 21,533 test | Subset of test | Earliest product $\rightarrow$ `train_reviews`; latest product $\rightarrow$ `test_reviews`. |
| **3+ product authors (`n_prod >= 3`)** | 10,614 | 26,037 train + 10,614 val + 10,614 test | Subset of val & test | Earlier products $\rightarrow$ `train_reviews`; 2nd latest $\rightarrow$ `val_reviews`; latest $\rightarrow$ `test_reviews`. |
| **Total `train_reviews`** | 156,354 | **172,113** | — | **Sole source** for training review features (**394** reviewed products, **10** zero-train-review products). |
| **Total `val_reviews`** | 10,614 | **10,614** | **8,393** | Used exclusively for hybrid hyperparameter grid search. |
| **Total `test_reviews`** | 32,147 | **32,147** | **23,962** | Held out strictly until final evaluation (`0` overlap with `train` or `val`). |

> **Test-Query Count Audit Reconciliation (`23,962` Verified):** All canonical Phase 5 artifacts (`notebooks/phase5_evaluation.py`, `models/recommendation_metadata.json`, and `reports/recommendation_evaluation_report.md` Section 6) confirm **`23,962`** eligible test queries. An earlier pre-split exploratory check (`23,959`) differed by 3 authors (`1182302059`, `1376344622`, `1457812740`) who reviewed the same training product twice with declining ratings (`4→1`, `4→3`, `5→3`); because `create_chronological_split` keeps all raw reviews of assigned `train` pairs in `train_reviews`, those 3 authors retain a positive training seed while maintaining strict zero overlap across splits.

---

## 12. Data Leakage Prevention

1. **Full-Data Review Table Excluded Offline:** `dataset/processed/features/product_review_features.csv` (which aggregates all `214,942` reviews) was **never** loaded during Phase 5 model training, validation tuning, or test evaluation.
2. **Intrinsic Content Independence:** `content_based_model.pkl` was trained exclusively on `product_features.csv`, which contains zero review counts, star ratings, or sentiment signals.
3. **Train-Only Signal Aggregation:** All Bayesian ratings, popularity normalization, sentiment averages, and `cust_skin_signals` evaluated in Phase 5 were recomputed solely on `train_reviews` (`172,113` rows).
4. **Zero User-Item Leakage Across Splits:** Within multi-product users, `(author_id, product_id)` pairs are disjoint across `train`, `val`, and `test`, and already-reviewed training products are masked (`-np.inf`) during ranking so a model cannot score points by recommending a product the user already reviewed in `train`.
5. **Untouched Test Holdout:** Validation weight tuning touched only the `8,393` queries from `val_reviews`; `test_reviews` was evaluated once after weight selection.

---

## 13. Cold-Start Product Handling

- **Exact Scope Counts:** In the complete moisturiser catalog (`moisturisers.csv`), **9** products have zero reviews (`P468407`, `P474858`, `P477811`, `P481168`, `P503998`, `P504011`, `P504674`, `P504698`, `P505335`). In the chronological training split (`train_reviews`), **10** products have zero training reviews (those `9` plus `P501585`, whose review(s) fell into a held-out split).
- **No Fabricated Ratings:** Cold-start products keep `ReviewQual = NaN` and `CustSkinEvidence = NaN` rather than filling missing ratings with `0` or global averages.
- **How Models Score Cold-Start Items:**
  - `Review/Popularity Baseline`: assigns `-1.0`, burying all cold-start products at the bottom.
  - `Hybrid Model`: renormalizes weights over non-`NaN` metadata (`ContentSim` + `ExplicitSkinFit` if tagged). All **404** products receive finite, valid scores (`all_cold_start_finite_in_hybrid = True`).
- **Verified Surface Behavior (`models/recommendation_metadata.json`):** When queried with their nearest reviewed neighbor, cold-start products with strong formulation/brand alignment rank **#1** even under the Hybrid model:
  - `P481168` (*Mini The Dewy Skin Cream*, Tatcha) $\leftrightarrow$ `P441101` (`sim = 0.9961`) $\rightarrow$ Content **#1**, Hybrid **#1**.
  - `P468407` (*Vital Perfection Uplifting and Firming Day Cream SPF 30*, Shiseido) $\leftrightarrow$ `P457854` (`sim = 0.9941`) $\rightarrow$ Content **#1**, Hybrid **#1**.
  - `P501585` (*Super Restorative Anti-Aging Night Moisturizer*, Clarins) $\leftrightarrow$ `P501566` (`sim = 0.9932`) $\rightarrow$ Content **#1**, Hybrid **#1**.
  - `P504674` (*Even Better Brightening Moisturizer SPF 20*, CLINIQUE) $\leftrightarrow$ `P468351` (`sim = 0.7864`) $\rightarrow$ Content **#1**, Hybrid **#1**.

---

## 14. Model Evaluation Methodology

- **Offline Ranking Benchmark (`notebooks/phase5_evaluation.py`):** All 4 model configurations (`Content-Based`, `Review/Popularity Baseline`, `Hybrid Validation-Tuned`, and `Hybrid Skin-Aware Reference`) were evaluated across the **exact same `23,962` eligible test queries** and the **exact same `404`-product catalogue** at cutoffs $K \in \{5, 10, 20\}$, plus skin-type stratification (`@10`) and cold-start rank verification.
- **End-to-End Runtime & QA Verification (`reports/final_end_to_end_qa_report.md`):** Alongside offline ML metrics, the production Flask API + SQLite + Frontend stack passed **30/30 Python `unittest` tests (`7.130s`)** (including 15 dedicated backend API/cold-start/budget/ingredient guard tests and 5 image-integrity tests across all `485` image assets) plus **16/16 live HTTP QA checks** across all `4` skin types and both `new` and `existing` workflows.

---

## 15. Precision@K, Recall@K, NDCG@K and Coverage@K Explanations

Because each held-out user query $q \in Q$ has **exactly one** ground-truth held-out positive target item $i_q^*$ (`rating >= 4`), let $\text{TopK}(q)$ be the top-$K$ ranked predictions and $r_q \in \{1, \dots, K\}$ be the rank of $i_q^*$ if $i_q^* \in \text{TopK}(q)$ (hit $\mathbb{1}_{\text{hit}}(q, K) = 1$, else $0$):

1. **Precision@K (Accuracy inside the Top-K list):** Proportion of the $K$ recommended items that are relevant.
   $$\text{Precision@}K = \frac{1}{|Q|} \sum_{q \in Q} \frac{\mathbb{1}_{\text{hit}}(q, K)}{K}$$
   *Note:* Because each query has 1 target item, maximum possible `Precision@K` is $1/K$ (`0.20` at `@5`, `0.10` at `@10`, `0.05` at `@20`), and `Precision@K = Recall@K / K`.

2. **Recall@K (Hit Rate):** Fraction of test queries where the user's held-out liked product appears anywhere in the top $K$ recommendations.
   $$\text{Recall@}K = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}_{\text{hit}}(q, K)$$

3. **NDCG@K (Normalized Discounted Cumulative Gain):** Rewards ranking the held-out target **higher** inside the top $K$ rather than merely including it near rank $K$. With 1 binary relevant item per query ($\text{IDCG@}K = 1.0$):
   $$\text{NDCG@}K = \frac{1}{|Q|} \sum_{q \in Q} \frac{\mathbb{1}_{\text{hit}}(q, K)}{\log_2(r_q + 1)}$$

4. **Coverage@K (Catalog Diversity):** Fraction of the **404** catalog products recommended at least once across all $|Q|$ users—essential for detecting popularity traps.
   $$\text{Coverage@}K = \frac{\left|\bigcup_{q \in Q} \text{TopK}(q)\right|}{404}$$

---

## 16. Actual Evaluation Results

### 16.1 Validation Grid Selection Summary (`n = 8,393` Eligible Validation Queries)

| Model / Configuration (`w_c, w_r, w_se, w_sc`) | `P@10` | `R@10` | `NDCG@10` | `Coverage@10` | `Unique@10` |
|---|---:|---:|---:|---:|---:|
| **Content-Only Baseline** (`1.00, 0.00, 0.00, 0.00`) | 0.02188 | 0.21875 | 0.18224 | **0.9777** | **395 / 404** |
| **Review / Popularity Baseline** (`0.00, 1.00, 0.00, 0.00`) | 0.01581 | 0.15811 | 0.08731 | 0.0446 | 18 / 404 |
| **Skin-Aware Grid Runner-Up** (`0.40, 0.55, 0.00, 0.05`) | 0.02780 | 0.27797 | 0.20954 | 0.6188 | 250 / 404 |
| **Balanced Runner-Up** (`0.50, 0.50, 0.00, 0.00`) | 0.02780 | 0.27797 | 0.20979 | 0.7129 | 288 / 404 |
| **Best Validation-Tuned Hybrid** (`0.45, 0.55, 0.00, 0.00`) | **0.02805** | **0.28047** | **0.21029** | 0.6584 | 266 / 404 |

### 16.2 Overall Held-Out Test Comparison (`n = 23,962` Eligible Test Queries)

| Model Configuration (`w_c, w_r, w_se, w_sc`) | `P@5` | `R@5` | `NDCG@5` | `Cov@5` (`Unique`) | `P@10` | `R@10` | `NDCG@10` | `Cov@10` (`Unique`) | `P@20` | `R@20` | `NDCG@20` | `Cov@20` (`Unique`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Content-Based Model** (`1.0, 0, 0, 0`) | 0.05505 | 0.27527 | 0.25616 | 0.9653 (390) | 0.02947 | 0.29472 | 0.26250 | **0.9901 (400)** | 0.01613 | 0.32264 | 0.26951 | **1.0000 (404)** |
| **Review/Popularity Baseline** (`0, 1.0, 0, 0`) | 0.01958 | 0.09791 | 0.05691 | 0.0297 (12) | 0.01665 | 0.16647 | 0.08028 | 0.0446 (18) | 0.01164 | 0.23279 | 0.09731 | 0.0718 (29) |
| **Hybrid (Validation-Tuned)** (`0.45, 0.55, 0, 0`) | 0.05904 | 0.29518 | 0.26616 | 0.6485 (262) | **0.03395** | **0.33950** | **0.28037** | 0.7054 (285) | **0.02003** | **0.40068** | **0.29583** | 0.7525 (304) |
| **Hybrid (Skin-Aware Ref.)** (`0.42, 0.50, 0.03, 0.05`) | **0.05914** | **0.29568** | **0.26653** | 0.6485 (262) | 0.03352 | 0.33516 | 0.27940 | 0.7054 (285) | 0.01903 | 0.38069 | 0.29078 | 0.7624 (308) |

- **Relative Improvements at `@10`:** The **Validation-Tuned Hybrid Model** outperforms Content-Only by **+6.81% NDCG@10** (`0.28037` vs. `0.26250`) and **+15.19% Recall@10** (`0.33950` vs. `0.29472`), and outperforms the Review/Popularity baseline by **+249.2% NDCG@10** (`0.28037` vs. `0.08028`) while expanding `@10` catalog coverage from **18 products (4.46%)** to **285 products (70.54%)**.

### 16.3 Test Evaluation Stratified by Customer Skin Type (`@10`)

| Customer Skin Type | Queries (`n`) | Content `NDCG@10` | Review `NDCG@10` | Tuned Hybrid `NDCG@10` | Tuned Hybrid `R@10` | Skin-Aware `NDCG@10` | Skin-Aware `R@10` | Tuned `Cov@10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dry` | 5,009 | 0.26878 | 0.08553 | 0.29283 | 0.35676 | **0.29438** | 0.35676 | 0.6485 (262) |
| `oily` | 2,377 | 0.25953 | 0.07227 | **0.26820** | 0.31931 | 0.26004 | **0.32183** | 0.5965 (241) |
| `combination` | 12,791 | 0.25727 | 0.07939 | **0.27398** | **0.33172** | 0.27322 | 0.32546 | 0.6708 (271) |
| `normal` | 3,130 | 0.25318 | 0.07950 | **0.27498** | **0.33866** | 0.27444 | 0.32939 | 0.6411 (259) |
| `Missing` | 655 | 0.37199 | 0.09040 | **0.37986** | **0.43664** | 0.37926 | 0.43511 | 0.4876 (197) |

---

## 17. Strengths and Limitations

### Strengths
- **Leak-Free & Reproducible Pipeline:** Deterministic within-user chronological splitting (`RANDOM_SEED = 42`), strict separation of intrinsic features (`product_features.csv`) from review targets, and zero test overlap.
- **High Catalog Diversity Without Sacrificing Accuracy:** Overcomes the popularity trap (`4.46%` $\rightarrow$ `70.54%` `@10` coverage) while delivering top `NDCG@10` and `40.07%` `Recall@20`.
- **Dual Cold-Start Support:** Serves all `404` products (no fabricated ratings for unreviewed launches) and serves history-free new users via explicit skin-type, ingredient, and budget signals.
- **Transparent Ingredient & Price Safety:** Strictly isolates Sephora `"Best for ..."` suitability tags from historical customer skin-type statistics, excludes missing-INCI products on `avoid_ingredients`, and flags INR conversions as illustrative.

### Limitations (Reported Transparently)
1. **Why Separate Skin Weights Tuned to `0.0` Globally:** Scalar skin weights lowered global `NDCG@10` slightly (`0.28037` vs. `0.27940`), except on `dry` skin (`0.29438`), because `explicit_suitable_*` is already inside View B of `content_based_model.pkl` and `219/404` products lack explicit skin badges (`63` tagged `oily`). That is why `(0.45, 0.55, 0.0, 0.0)` is used for existing users while `(0.42, 0.50, 0.03, 0.05)` is preserved for new users without history.
2. **Moderate-Similarity Cold-Start Trade-off:** When a cold-start product has only moderate cosine similarity (`~0.35–0.49`) to a user's seed, weight renormalization yields a hybrid score equal to its content similarity, which can still be outranked by popular reviewed items (`rank 228–393` in hybrid vs. `1–6` in content-only for e.g. `P503998`, `P477811`, `P474858`).
3. **Single Held-Out Item & Same-Day Ties:** `Precision@K` is bounded above by `1/K` due to 1 positive target per test query; additionally, `8,510` of `32,147` multi-product authors shared `submission_time` dates, requiring deterministic `product_id` tie-breaking.
4. **Offline Review Proxy vs. Causal Purchase:** Held-out Sephora reviews measure alignment with products a user reviewed and rated `>= 4`, not true unobserved purchases or clinical suitability.
5. **Single-Review User Exclusion & Sparse Text Gaps:** `124,207` single-product authors (`79.4%`) cannot be evaluated for history-based personalisation, and `5` SKUs lack `ingredients` while `58` lack `highlights`.

---

## 18. Possible Future Improvements

1. **Implicit Feedback & Online Re-Ranking:** Incorporate authenticated runtime signals persisted in SQLite (`saved_products` and `recommendation_history` clicks) as implicit positive feedback in a future iteration.
2. **Sub-Word / Synonym-Aware Ingredient Embeddings:** Expand INCI matching beyond rule-based `INGREDIENT_SYNONYMS` using character n-grams or domain cosmetic ontologies to capture close chemical derivatives automatically.
3. **Cold-Start Boost Calibration:** Introduce a bounded freshness/exploration factor for verified new launches with missing reviews so moderate-similarity cold-start formulations surface more reliably.
4. **Live Currency / Regional Catalog Feeds:** Replace the fixed illustrative `1 USD = ₹85.00` rate with live verified domestic retail pricing and stock availability.
5. **Pairwise / Learning-to-Rank Calibration (if Future Multi-Signal Logs Scale):** Once multi-interaction session feedback is collected, train and evaluate calibrated learning-to-rank combinations rather than fixed grid weights—re-evaluating chronologically with the same strict leakage guards.
