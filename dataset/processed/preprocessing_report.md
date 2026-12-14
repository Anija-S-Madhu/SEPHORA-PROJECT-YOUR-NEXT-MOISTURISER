# Phase 3: Data Cleaning & Preprocessing Report

**Project:** SEPHORA – Predict Your Next Moisturiser  
**Raw Data Source:** `dataset/raw/` (6 CSV files — completely unmodified)  
**Processed Output Directory:** `dataset/processed/`  
**Configurable USD-to-INR Conversion Rate:** `USD_TO_INR_RATE = 85.0` (1 USD = ₹85.00 INR)  
**Scope:** Phase 3 data cleaning & preprocessing only (no ML model training, no frontend development).

---

## 1. Output Artifacts Created

| Output File | Rows | Columns | Description |
|---|---:|---:|---|
| `dataset/processed/cleaned_products.csv` | 8,494 | 32 | Full Sephora product catalog cleaned without record deletion, preserving USD prices and adding INR prices, normalized ingredients, and cleaned highlights |
| `dataset/processed/moisturisers.csv` | 404 | 34 | Selected facial moisturiser catalog matching exact Phase 3 scope (`Skincare > Moisturizers` restricted to `Moisturizers`, `Night Creams`, and `P505209`) |
| `dataset/processed/cleaned_reviews.csv` | 214,942 | 23 | Customer reviews joined to the 404 facial moisturisers on `product_id`, deduplicated, NLP-cleaned, and enriched with INR prices |
| `dataset/processed/data_quality_summary.csv` | 89 | 9 | Column-level schema, dtype, non-null count, missing count/%, and unique count across all 3 processed CSVs |
| `dataset/processed/preprocessing_report.md` | — | — | Documentation of scope, preprocessing decisions, and quality metrics |

---

## 2. Facial Moisturiser Scope Verification

Products were filtered from `cleaned_products.csv` using:
- `primary_category == "Skincare"`
- `secondary_category == "Moisturizers"`
- `tertiary_category.isin(["Moisturizers", "Night Creams"]) | (product_id == "P505209")`

### Scope Breakdown (Verified Total = **404 Products**)

| Tertiary Category | Product Count | Notes |
|---|---:|---|
| `Moisturizers` | 386 | Core facial creams, lotions, and gel moisturisers |
| `Night Creams` | 17 | Overnight facial creams |
| `NaN` (`P505209`) | 1 | *Barrier Culture Moisturizer with Niacinamide & Squalane* (The Nue Co.) |
| **Total Selected** | **404** | **Matches expected count of 404 exactly** |

**Explicitly Excluded (`Skincare > Moisturizers` non-cream subcategories):**
- `Face Oils` (66), `Mists & Essences` (67), `Decollete & Neck Creams` (10), `BB & CC Creams` (4).

---

## 3. Preprocessing Decisions

### 3.1 Product Information Cleaning (`cleaned_products.csv` & `moisturisers.csv`)
- **Identifier Preservation:** Preserved `product_id` and `brand_id` as stripped strings (`0` missing, `0` duplicates).
- **Text & Metadata Normalization:** Applied Unicode NFKC normalization, HTML entity unescaping, and whitespace collapsing across `product_name`, `brand_name`, `size`, `variation_type`, `variation_value`, `variation_desc` (variant/shade description field in `product_info.csv`), and category columns.
- **Missing Value Policy:** Preserved genuine missingness (`NaN`) rather than fabricating values. Crucially, missing `rating` (`278` in full catalog; `9` in `moisturisers.csv`) and missing `reviews` (`278` in full catalog; `9` in `moisturisers.csv`) were **NOT** filled with `0`.
- **Highlights Cleaning:** Parsed serialized Python lists in `highlights` via `ast.literal_eval`, normalized whitespace, deduplicated tags case-insensitively per product, and generated `highlights_clean` (`" | "`-delimited) and `highlights_count`.
- **Ingredient Normalization:** Parsed `ingredients` lists, split comma-separated INCI names outside parentheses (`re.split(r",\s*(?![^()]*\))", ...)`), stripped footnote markers (`*`, `†`, `‡`, trailing periods), removed section headers ending in `:` and boilerplate disclaimers (`Please note...`, `May contain...`), standardized water variants (`Water`, `Aqua`, `Eau`, `Water/Aqua/Eau`, `Water (Aqua, Eau)`, `Purified Water`, etc.) to `water (aqua/eau)`, lowercased tokens, and deduplicated per product while preserving order (`ingredients_normalized` and `ingredient_count`). Both raw `ingredients` and normalized `ingredients_normalized` are retained.
- **Pricing (USD + Configurable INR):** Preserved original `price_usd`, `value_price_usd`, `sale_price_usd`, `child_max_price`, and `child_min_price` unchanged, and created `price_inr = round(price_usd * 85.0, 2)` (`USD_TO_INR_RATE = 85.0`).
  - In `moisturisers.csv` (`n = 404`): `price_usd` ranges from **$7.99 to $400.00** (mean **$76.71**, median **$59.00**); `price_inr` ranges from **₹679.15 to ₹34,000.00** (mean **₹6,520.69**, median **₹5,015.00**).

### 3.2 Review Streaming, Joining & Cleaning (`cleaned_reviews.csv`)
- **Memory-Efficient Processing:** Streamed all five raw review CSVs in **100,000-row chunks** while dropping the unnecessary raw CSV index column `Unnamed: 0` at read time (`usecols` of 18 domain columns) and filtering immediately to the 404 moisturiser `product_id`s.
- **Identifier & Attribute Preservation:** Loaded `author_id` and `product_id` explicitly as `string` (preserving the non-numeric `author_id` values without casting errors). Preserved `skin_type`, `skin_tone`, `eye_color`, `hair_color`, and `is_recommended` (nullable `Int64`: `1`, `0`, or `<NA>`), without imputing missing values.
- **Duplicate Review Removal:**
  - Raw joined moisturiser reviews across the 5 shards: **215,039 rows** (`128,711` from `reviews_0-250.csv`, `39,080` from `reviews_250-500.csv`, `19,496` from `reviews_500-750.csv`, `20,224` from `reviews_750-1250.csv`, and `7,528` from `reviews_1250-end.csv`).
  - Sorting stably by `total_feedback_count` descending retained the freshest scrape snapshot when identical reviews were scraped twice with updated feedback counts:
    - Exact 18-column duplicates: **43**
    - Additional re-scraped duplicates sharing `(author_id, product_id, submission_time, review_text)` with updated feedback counts: **54**
    - Empty-text (`review_text` is `NaN`) duplicates on `(author_id, product_id, submission_time, rating, review_title, skin_type, skin_tone)`: **0**
    - **Total duplicates removed: 97** -> **Final `cleaned_reviews.csv` row count: 214,942** across **156,354 unique authors** and **395 products**.
- **NLP Text Cleaning:** Preserved lightly normalized `review_text` and `review_title` (HTML unescaped, Unicode NFKC, whitespace collapsed) and created NLP-ready `review_text_clean` and `review_title_clean` (lowercased, URLs removed, smart quotes/dashes normalized, non-alphanumeric punctuation stripped) plus `review_length_chars` and `review_word_count`.
- **INR Conversion:** Preserved `price_usd` and added `price_inr` (`USD_TO_INR_RATE = 85.0`).

---

## 4. Unmatched Product ID Check

- **Review Catalog Integrity (Global):** Across all **1,094,411** rows in the five raw review CSVs, **0 rows** had an unmatched `product_id` relative to `product_info.csv`.
- **Selected Moisturisers Without Reviews (Cold-Start Products):** Out of the **404** selected facial moisturisers, **395** matched review rows (`has_reviews = 1`) and **9** had **0 rows** in the review CSVs (`has_reviews = 0`, matching the 9 moisturisers with `NaN` `rating`/`reviews` in `product_info.csv`):

| `product_id` | Product Name | Brand | Price (USD) | Price (INR) |
|---|---|---|---:|---:|
| `P503998` | Algae Peptide Regenerative Moisturizer | Algenist | $98.00 | ₹8,330.00 |
| `P505335` | Hydra-Essentiel Silky Moisturizer with Double Dose Hyaluronic Acid | Clarins | $49.00 | ₹4,165.00 |
| `P504674` | Even Better Brightening Moisturizer SPF 20 | CLINIQUE | $59.00 | ₹5,015.00 |
| `P504011` | Super Anti-Aging Night Cream | Dr. Barbara Sturm | $395.00 | ₹33,575.00 |
| `P477811` | Rare Earth Pore Minimizing Lotion | Kiehl's Since 1851 | $33.00 | ₹2,805.00 |
| `P474858` | Hydra Prep Soothing & Hydrating Gel | Shani Darden Skin Care | $38.00 | ₹3,230.00 |
| `P468407` | Vital Perfection Uplifting and Firming Day Cream SPF 30 | Shiseido | $140.00 | ₹11,900.00 |
| `P504698` | Bio Hyaluronic Moisturizer Cream | SOBEL SKIN Rx | $95.00 | ₹8,075.00 |
| `P481168` | Mini The Dewy Skin Cream Plumping & Hydrating Moisturizer | Tatcha | $22.00 | ₹1,870.00 |

---

## 5. Final Data Quality Summary

### 5.1 `moisturisers.csv` (`404 rows × 34 columns`)
- **0 missing values** in: `product_id`, `product_name`, `brand_id`, `brand_name`, `loves_count`, `price_usd`, `price_inr`, `primary_category`, `secondary_category`, `cleaned_review_count`, `has_reviews`, `ingredient_count`, `highlights_count`, and all 5 binary merchandising flags.
- **Controlled / Expected Missingness:** `rating` (`9`, 2.23%), `reviews` (`9`, 2.23%), `ingredients` & `ingredients_normalized` (`5`, 1.24%), `size` (`5`, 1.24%), `variation_type` (`14`, 3.47%), `variation_value` (`17`, 4.21%), `highlights` & `highlights_clean` (`58`, 14.36%), `tertiary_category` (`1`, 0.25% — `P505209`), `child_max_price` & `child_min_price` (`326`, 80.69%), `value_price_usd` & `sale_price_usd` (`401`, 99.26%), `variation_desc` (`404`, 100.0% — none of the 404 moisturisers have shade/variant descriptions).
- **Ingredients Complexity (`n = 399` with ingredients):** Mean **43.82** unique normalized ingredients, median **43.0**, range **9–103**.

### 5.2 `cleaned_reviews.csv` (`214,942 rows × 23 columns`)
- **0 missing values** in: `author_id`, `rating`, `total_feedback_count`, `total_neg_feedback_count`, `total_pos_feedback_count`, `submission_time`, `product_id`, `product_name`, `brand_name`, `price_usd`, `price_inr`.
- **Missing Counts in Optional/Profile/NLP Fields:**
  - `review_text`: `198` (0.09%) | `review_text_clean`: `201` (0.09% — 3 reviews contained only punctuation/symbols)
  - `review_title`: `60,965` (28.36%) | `review_title_clean`: `61,064` (28.41%)
  - `skin_type`: `17,562` (8.17%)
  - `is_recommended`: `27,825` (12.95%)
  - `skin_tone`: `32,274` (15.02%)
  - `eye_color`: `36,520` (16.99%)
  - `hair_color`: `40,364` (18.78%)
  - `helpfulness`: `124,912` (58.11% — structural `NaN` where `total_feedback_count == 0`)
- **Final `skin_type` Breakdown (`n = 214,942`):** `combination`: **107,646** (50.08%), `dry`: **41,564** (19.34%), `normal`: **26,231** (12.20%), `oily`: **21,939** (10.21%), `Missing`: **17,562** (8.17%).
- **Final `rating` Breakdown:** 5★ **137,011** (63.74%), 4★ **41,324** (19.23%), 3★ **16,446** (7.65%), 2★ **10,085** (4.69%), 1★ **10,076** (4.69%).
- **Final `is_recommended` Breakdown:** `1` (Yes): **159,399**, `0` (No): **27,718**, `<NA>` (Missing): **27,825**.

---

*Detailed per-column metrics are available in `dataset/processed/data_quality_summary.csv`.*
