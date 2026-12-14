# Phase 4: Feature Engineering Report

**Project:** SEPHORA – Predict Your Next Moisturiser  
**Reproducible Script:** `notebooks/phase4_feature_engineering.py`  
**Input Files (Read-Only):**
- `dataset/processed/moisturisers.csv` (404 rows × 34 cols)
- `dataset/processed/cleaned_reviews.csv` (214,942 rows × 23 cols)
- `dataset/processed/cleaned_products.csv` (8,494 rows × 32 cols)

**Output Directory:** `dataset/processed/features/`
- `product_features.csv` (404 rows × 102 cols)
- `product_review_features.csv` (404 rows × 48 cols)
- `ingredient_vocabulary.csv` (2,574 rows × 7 cols)
- `feature_engineering_report.md` (this document)

---

## 1. Executive Summary & Verification Metrics

| Metric | Observed Value |
|---|---:|
| Facial moisturiser products processed | **404** |
| Products with customer reviews (`has_reviews == 1`) | **395** |
| Cold-start products without reviews (`has_reviews == 0`) | **9** (all retained) |
| Unique normalized ingredients (`ingredient_vocabulary.csv`) | **2,574** |
| `product_features.csv` dimensions | **404 rows × 102 columns** (90 numerical + 12 string/text) |
| `product_review_features.csv` dimensions | **404 rows × 48 columns** (47 numerical + 1 identifier) |
| Review-level sentiment vs. star rating Pearson *r* (`n = 214,741`) | **0.4811** |
| Products with explicit Sephora skin-suitability highlights | **185 / 404** (219 preserved as `<NA>`) |

---

## 2. Data Leakage Prevention & Cold-Start Guarantees

1. **Strict Separation of Intrinsic vs. Review Features:**
   - `product_features.csv` is constructed **exclusively** from intrinsic product metadata in `moisturisers.csv` and `cleaned_products.csv` (brand, category, price, size, ingredients, highlights, explicit skin suitability tags, merchandising flags, and content text).
   - It intentionally **excludes** `rating`, `reviews`, `loves_count`, and all customer review aggregates so content-based and cold-start pipelines cannot leak review targets or popularity signals.
2. **Held-Out Test Leakage Prevention for Phase 5:**
   - `product_review_features.csv` provides a full-dataset product review summary across all `214,942` reviews in `cleaned_reviews.csv`.
   - **Important Residual Leakage Warning:** If Phase 5 trains or evaluates a supervised model or collaborative/hybrid recommender on a user-level or temporal train/test split of `cleaned_reviews.csv`, loading `product_review_features.csv` directly would leak held-out test reviews into training aggregates. To eliminate this risk, `notebooks/phase4_feature_engineering.py` exposes `compute_product_review_features(reviews_df, moist_df)`, which Phase 5 **must** call strictly on `train_reviews` inside each split/fold.
3. **Cold-Start Retention:**
   - All **404** moisturiser products—including the **9** products with `0` reviews (`P503998`, `P505335`, `P504674`, `P504011`, `P477811`, `P474858`, `P468407`, `P504698`, `P481168`)—are retained in both `product_features.csv` and `product_review_features.csv` (`review_count = 0`, `has_reviews = 0`, and `NaN` for averages/percentages/sentiment).

---

## 3. Output Dataset Dictionaries

### 3.1 `ingredient_vocabulary.csv` (2,574 rows × 7 columns)
Derived from the 399 moisturisers with non-null `ingredients_normalized` in `moisturisers.csv`.

| Column | Dtype | Source & Definition |
|---|---|---|
| `ingredient_id` | `str` | Sequential ID (`ING_0001`–`ING_2574`) ordered by descending product count |
| `ingredient_name` | `str` | Canonical normalized INCI ingredient name |
| `tfidf_token` | `str` | Space-safe underscore-joined token for vectorizers |
| `product_count` | `int` | Number of facial moisturisers containing this ingredient |
| `product_share_pct` | `float` | `product_count / 399 * 100` (share among products with ingredient data) |
| `idf_weight` | `float` | Smooth IDF: `ln((1 + 399) / (1 + product_count)) + 1` |
| `in_top_30` | `int` | `1` if ranked in top 30 most frequent ingredients, else `0` |

---

### 3.2 `product_features.csv` (404 rows × 102 columns)

#### A. Identifiers, Categories & Merchandising Flags (14 columns)
- **Identifiers & Strings (`product_id`, `product_name`, `brand_id`, `brand_name`, `primary_category`, `secondary_category`, `tertiary_category`):** Preserved as `string` from `moisturisers.csv`. Only `tertiary_category` has `1` missing value (`P505209`).
- `is_night_cream` (`Int64`): `1` if `tertiary_category == 'Night Creams'` (`17` products), else `0`.
- `limited_edition`, `new`, `online_only`, `out_of_stock`, `sephora_exclusive`, `child_count` (`Int64`): Preserved from `moisturisers.csv` (`0` missing).

#### B. Price & Size Numerical Features (13 columns)
- `price_usd`, `price_inr` (`float64`): Preserved USD and INR (`USD_TO_INR_RATE = 85.0`) prices (`0` missing).
- `log_price_usd` (`float64`): `ln(1 + price_usd)`.
- `price_usd_zscore`, `price_usd_minmax` (`float64`): Standardized (z-score) and min-max `[0, 1]` scaled across the 404 moisturisers.
- `price_percentile_in_moisturisers` (`float64`): Percentile rank (0–100) among the 404 moisturisers.
- `price_percentile_in_skincare` (`float64`): Percentile rank (0–100) against all `2,420` `Skincare` products in `cleaned_products.csv`.
- `price_tier` (`string`): Quartile-based tier (`Budget (<= $39)`, `Mid-Range ($39-$59)`, `Premium ($59-$85)`, `Luxury (> $85)`).
- `size_ml_approx` (`float64`): Volume parsed from `size` (`mL`, `g` as 1:1 proxy, or `fl oz × 29.5735`). Preserves `NaN` for the `5` products missing `size`.
- `price_per_ml_usd`, `price_per_ml_inr` (`float64`): Unit prices (`5` missing where `size_ml_approx` is `NaN`).
- `has_sale_price`, `has_value_price` (`Int64`): Binary availability flags from `sale_price_usd` / `value_price_usd` (`0` missing).

#### C. Ingredient Features (40 columns)
- `has_ingredients` (`Int64`): `1` (`399` products) or `0` (`5` products).
- `ingredient_count`, `ingredient_count_zscore` (`Int64`, `float64`): Number of unique normalized ingredients and z-score; **`5` missing** preserved (`NaN` when `has_ingredients == 0`).
- `ingredients_normalized`, `ingredients_text_for_tfidf` (`string`): Pipe-delimited canonical names and space-joined atomic tokens (`5` missing preserved).
- **25 Top Ingredient Binary Indicators (`ing_<ingredient>`):** Indicators (`1`/`0`, `<NA>` for the `5` products missing ingredients) for the 25 most frequent ingredients: `glycerin`, `water_aqua_eau`, `phenoxyethanol`, `butylene_glycol`, `tocopherol`, `sodium_hyaluronate`, `citric_acid`, `dimethicone`, `xanthan_gum`, `ethylhexylglycerin`, `caprylyl_glycol`, `caprylic_capric_triglyceride`, `tocopheryl_acetate`, `propanediol`, `cetearyl_alcohol`, `squalane`, `potassium_sorbate`, `glyceryl_stearate`, `sodium_hydroxide`, `carbomer`, `disodium_edta`, `sodium_benzoate`, `linalool`, `limonene`, `pentylene_glycol`.
- **10 Formulation/Active Family Indicators (`ing_family_*`):** Regex-matched across `ingredients_normalized` (`1`/`0`, `<NA>` for `5` missing): `hyaluronic`, `niacinamide`, `ceramide`, `squalane`, `peptides`, `vitamin_c`, `aha_bha`, `retinoid`, `fragrance_parfum`, `silicones`.

#### D. Highlights, Explicit Skin Suitability & Content Text Features (35 columns)
- `has_highlights` (`Int64`): `1` (`346` products) or `0` (`58` products).
- `highlights_clean` (`string`), `highlights_count` (`Int64`): Preserves `NaN` for the `58` products without highlights.
- **Explicit Product Skin Suitability (5 columns — strictly from `"Best for ... Skin"` tags in `highlights_clean`):**
  - `has_explicit_skin_suitability_tag` (`Int64`): `1` for **185** products with an explicit Sephora `"Best for ... Skin"` badge; `0` for **219** products without one.
  - `explicit_suitable_dry` (`Int64`): `1` (**121**), `0` (**64**), `<NA>` (**219**).
  - `explicit_suitable_oily` (`Int64`): `1` (**63**), `0` (**122**), `<NA>` (**219**).
  - `explicit_suitable_combination` (`Int64`): `1` (**136**), `0` (**49**), `<NA>` (**219**).
  - `explicit_suitable_normal` (`Int64`): `1` (**138**), `0` (**47**), `<NA>` (**219**).
  - *Note:* When a product lacks any `"Best for ... Skin"` badge (`219` products), suitability is preserved as `<NA>` rather than fabricated.
- **26 Highlight Claim/Benefit Indicators (`hl_*`):** Binary indicators (`1`/`0`, `<NA>` for the `58` products without highlights) covering benefits (`good_for_dryness`, `good_for_anti_aging`, `good_for_dullness`, `good_for_loss_of_firmness`, `good_for_redness`, `good_for_pores`, `good_for_acne_blemishes`, `good_for_dark_spots`, `hydrating`, `plumping`), formulation badges (`clean_at_sephora`, `vegan`, `cruelty_free`, `fragrance_free`, `hypoallergenic`, `oil_free`, `alcohol_free`, `without_parabens`, `without_silicones`, `spf_or_uv`), and highlighted actives (`hyaluronic_acid`, `niacinamide`, `vitamin_c`, `retinol`, `salicylic_acid`, `aha_glycolic_lactic`).
- `content_text` (`string`): Lowercased concatenation of `brand_name`, `product_name`, `tertiary_category`, `highlights_clean`, and `ingredients_text_for_tfidf` (`0` missing) prepared for content-based vectorization.

---

### 3.3 `product_review_features.csv` (404 rows × 48 columns)

Computed from `cleaned_reviews.csv` (`214,942` rows) and left-joined onto all `404` products in `moisturisers.csv`.

- **Overall Review Metrics (19 columns):** `product_id`, `has_reviews` (`395` with `1`, `9` cold-start with `0`), `review_count`, `unique_author_count`, `avg_review_rating` (`9` NaN), `median_review_rating` (`9` NaN), `std_review_rating` (`12` NaN — 9 cold-start + 3 single-review products), `pct_5_star_reviews`, `pct_4_5_star_reviews`, `pct_1_2_star_reviews` (`9` NaN each), `recommendation_non_null_count`, `recommendation_pct` (computed strictly over non-null `is_recommended`, `9` NaN), `sentiment_non_null_count`, `avg_sentiment_score`, `pct_positive_sentiment`, `pct_negative_sentiment` (computed from `review_text_clean` via deterministic lexicon + 2-token negation window, `9` NaN), `helpfulness_non_null_count`, `avg_helpfulness` (computed strictly over non-null `helpfulness` where `total_feedback_count > 0`, **`11` NaN** — 9 cold-start + 2 products with zero feedback votes), `avg_review_word_count` (`9` NaN).
- **Customer-Reported Skin-Type Statistics (25 columns — NOT explicit suitability claims):**
  - `cust_skin_missing_review_count` (`0` missing)
  - For each `st` in `{dry, oily, combination, normal}`:
    - `cust_skin_{st}_review_count` (`0` missing)
    - `cust_skin_{st}_share_pct` (`9` NaN for cold-start)
    - `cust_skin_{st}_avg_rating`, `cust_skin_{st}_avg_sentiment` (`NaN` if 0 reviews from that skin type: `19` missing for `dry`, `45` for `oily`, `11` for `combination`, `26` for `normal`)
    - `cust_skin_{st}_rec_non_null_count` (`0` missing)
    - `cust_skin_{st}_rec_pct` (non-null `is_recommended` % for that skin type: `20` missing for `dry`, `48` for `oily`, `12` for `combination`, `33` for `normal`)
  - *Interpretation Guardrail:* These columns describe **who bought and reviewed** the product and how satisfied those reviewers were—they do **not** prove dermatological suitability, which is tracked separately in `explicit_suitable_*`.
- **Scaled Summary Columns (4 columns):** `log_review_count` (`0` missing), `avg_review_rating_zscore` (`9` NaN), `recommendation_pct_zscore` (`9` NaN), `avg_sentiment_score_zscore` (`9` NaN).

---

## 4. Missing Values Summary Across Feature Datasets

- **`ingredient_vocabulary.csv`:** `0` missing values across all `2,574` rows.
- **`product_features.csv`:**
  - `tertiary_category`: `1` (`P505209`)
  - `size_ml_approx`, `price_per_ml_usd`, `price_per_ml_inr`: `5`
  - All `38` ingredient-derived columns (excluding `has_ingredients`): `5`
  - `highlights_clean`, `highlights_count`, and all `26` highlight flags (excluding `has_highlights`): `58`
  - `explicit_suitable_{dry,oily,combination,normal}`: `219` (products without an explicit Sephora `"Best for ... Skin"` highlight)
  - All identifiers, `price_usd`, `price_inr`, `log_price_usd`, `price_usd_zscore`, `price_usd_minmax`, percentiles, `price_tier`, merchandising flags, `has_*` flags, and `content_text`: **`0` missing**.
- **`product_review_features.csv`:**
  - All `15` count/flag columns and `log_review_count`: **`0` missing**
  - Global review averages/percentages/z-scores: **`9` missing** (the 9 cold-start products), except `std_review_rating` (`12`) and `avg_helpfulness` (`11`).
  - Skin-type-specific averages/recommendations: missing whenever a product has 0 reviews (or 0 valid `is_recommended` values) from that customer skin type.

---

*Phase 4 completed cleanly without training ML models or modifying Phase 1–3 files. Ready for Phase 5 upon approval.*
