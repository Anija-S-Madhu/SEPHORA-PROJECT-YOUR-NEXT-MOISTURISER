# Exploratory Data Analysis (EDA) Report — SEPHORA: Predict Your Next Moisturiser

**Project Directory:** `SEPHORA-PROJECT-YOUR-NEXT-MOISTURISER`  
**Raw Data Source:** `dataset/raw/` (6 unmodified CSV files)  
**Visualisations Folder:** `notebooks/eda_outputs/`  
**Scope:** Phase 2 EDA only (no original CSV modification, no record deletion, no model training).

---

## 1. Executive Summary

An exhaustive Exploratory Data Analysis was performed across all six raw Sephora CSV files (`product_info.csv` and five review shards `reviews_0-250.csv` through `reviews_1250-end.csv`). Key findings include:

1. **Dataset Scale & Scope:**
   - `product_info.csv` contains **8,494 products** across **27 columns** spanning 9 primary categories (`Skincare`, `Makeup`, `Hair`, `Fragrance`, `Bath & Body`, `Mini Size`, `Men`, `Tools & Brushes`, `Gifts`).
   - The five review CSVs contain **1,094,411 total review rows** across **19 identical columns**, spanning **2,351 unique products** from **2008-08-28 to 2023-03-21**.
   - **Critical Scope Finding:** **100% of the 2,351 products present in the review files belong exclusively to `primary_category == 'Skincare'`** (out of 2,420 Skincare products in `product_info.csv`; the remaining 69 Skincare products have `NaN` for `rating` and `reviews`). Non-Skincare categories (Makeup, Hair, Fragrance, Bath & Body, Men, etc.) have **zero** rows in the review CSVs.
2. **Facial Moisturisers Identification:**
   - Within `Skincare`, the secondary category `Moisturizers` contains **551 products** (`538` with reviews in `product_info.csv`, `13` without reviews).
   - Its `tertiary_category` breaks down into **386 core `Moisturizers`**, **67 `Mists & Essences`**, **66 `Face Oils`**, **17 `Night Creams`**, **10 `Decollete & Neck Creams`**, **4 `BB & CC Creams`**, and **1 `NaN`** (`P505209` — *Barrier Culture Moisturizer with Niacinamide & Squalane*).
   - Across the 5 review files, `secondary_category == 'Moisturizers'` accounts for **297,399 reviews** (27.18% of all review rows) from **202,152 unique authors**, while the stricter `tertiary_category == 'Moisturizers'` subset accounts for **206,124 reviews**.
3. **Data Quality & Missingness:**
   - `product_info.csv` has **0 exact duplicate rows** and **0 duplicate `product_id`s**. High missingness occurs only in optional/sparse promotional or variant fields (`sale_price_usd`: 96.8%, `value_price_usd`: 94.7%, `variation_desc`: 85.3%, `child_max_price`/`child_min_price`: 67.6%). Core fields (`product_id`, `product_name`, `brand_id`, `brand_name`, `loves_count`, `price_usd`, `primary_category`) have **0% missing values**.
   - Across the 1,094,411 review rows, **0 exact duplicates exist when including `Unnamed: 0`**, but **224 duplicate rows exist when excluding `Unnamed: 0`** (108 in `reviews_0-250.csv`, 42 in `reviews_250-500.csv`, 69 in `reviews_500-750.csv`, 5 in `reviews_750-1250.csv`, and 0 in `reviews_1250-end.csv`).
   - In the review files, `helpfulness` is missing for **561,592 rows (51.31%)**—verified to occur **100% of the time when `total_feedback_count == 0`** (0 missing when `total_feedback_count > 0`). Key recommender/NLP fields have moderate-to-low missingness: `skin_type` (**10.19%**), `is_recommended` (**15.35%**), `skin_tone` (**15.58%**), `review_title` (**28.39%**), and `review_text` (**0.13%**).
4. **Customer & Ingredient Signals:**
   - **97.82% (539/551)** of Moisturizers contain non-null `ingredients` strings (median **39** parsed ingredients per product, mean **38.96**, range **1–132**).
   - Ratings are strongly left-skewed toward positive scores (**63.9%** 5-star, **18.7%** 4-star in Moisturizers; overall Moisturizer review mean = **4.32**, recommendation rate = **84.61%** among non-null `is_recommended`).
   - Among Moisturizers reviews with reported `skin_type`, `combination` dominates (**48.38%** of all Moisturizer reviews), followed by `dry` (**18.58%**), `normal` (**11.69%**), and `oily` (**9.90%**), with `11.45%` missing.

---

## 2. Dataset Inventory, Dimensions & Schemas

### 2.1 File-Level Overview

| File Name | Size (Bytes) | Rows | Columns | Unique `product_id`s | Mean Review Rating | Date Range |
|---|---:|---:|---:|---:|---:|---|
| `product_info.csv` | 7,912,721 | 8,494 | 27 | 8,494 | — | — |
| `reviews_0-250.csv` | 282,260,770 | 602,130 | 19 | 250 | 4.3118 | 2008-08-28 to 2023-03-21 |
| `reviews_250-500.csv` | 100,294,822 | 206,725 | 19 | 249 | 4.2607 | 2008-08-29 to 2023-03-21 |
| `reviews_500-750.csv` | 56,306,953 | 116,262 | 19 | 249 | 4.2889 | 2008-08-29 to 2023-03-21 |
| `reviews_750-1250.csv` | 57,980,731 | 119,317 | 19 | 499 | 4.3481 | 2008-08-29 to 2023-03-21 |
| `reviews_1250-end.csv` | 24,193,736 | 49,977 | 19 | 1,104 | 4.2127 | 2008-09-06 to 2023-03-21 |
| **Total Reviews (5 Shards)** | **521,037,012** | **1,094,411** | **19** | **2,351** | **4.3007** | **2008-08-28 to 2023-03-21** |

> **Sharding Note:** The review files are partitioned by Skincare popularity rank (top 250 most-reviewed products in `0-250`, next ~250 in `250-500`, etc.), explaining why `reviews_0-250.csv` alone holds **55.02%** of all review rows (`602,130` of `1,094,411`) across just 250 products, while `reviews_1250-end.csv` holds only **4.57%** (`49,977` rows) across 1,104 long-tail products.

### 2.2 Schemas & Data Types

#### `product_info.csv` (27 columns)
- **Identifiers & Brand:** `product_id` (`str`), `product_name` (`str`), `brand_id` (`int64`), `brand_name` (`str`)
- **Popularity & Ratings:** `loves_count` (`int64`), `rating` (`float64`), `reviews` (`float64`)
- **Size & Variants:** `size` (`str`), `variation_type` (`str`), `variation_value` (`str`), `variation_desc` (`str`), `child_count` (`int64`), `child_max_price` (`float64`), `child_min_price` (`float64`)
- **Pricing:** `price_usd` (`float64`), `value_price_usd` (`float64`), `sale_price_usd` (`float64`)
- **Availability / Merchandising Flags (`int64` binary 0/1):** `limited_edition`, `new`, `online_only`, `out_of_stock`, `sephora_exclusive`
- **Formulation & Tags:** `ingredients` (`str` — serialized Python list), `highlights` (`str` — serialized Python list)
- **Taxonomy:** `primary_category` (`str`), `secondary_category` (`str`), `tertiary_category` (`str`)

#### `reviews_*.csv` (19 columns — identical across all 5 files)
- **Index & Keys:** `Unnamed: 0` (`int64`), `author_id` (`str` — mostly numeric, with 64 non-numeric IDs across all files), `product_id` (`str`), `product_name` (`str`), `brand_name` (`str`), `price_usd` (`float64`)
- **Review Signals:** `rating` (`int64`, 1–5), `is_recommended` (`float64`, 0.0/1.0/NaN), `helpfulness` (`float64`, 0.0–1.0/NaN), `total_feedback_count` (`int64`), `total_neg_feedback_count` (`int64`), `total_pos_feedback_count` (`int64`), `submission_time` (`str`, `YYYY-MM-DD`)
- **Text Content:** `review_text` (`str`), `review_title` (`str`)
- **Reviewer Attributes:** `skin_tone` (`str`), `eye_color` (`str`), `skin_type` (`str`), `hair_color` (`str`)

---

## 3. Missing Values, Duplicates & Cross-File Integrity

![Missing Values Analysis](eda_outputs/01_dataset_missingness.png)

### 3.1 Missing Values in `product_info.csv` (`n = 8,494`)

| Column | Missing Count | Missing % | Interpretation / Notes |
|---|---:|---:|---|
| `sale_price_usd` | 8,224 | 96.82% | Present only for discounted items |
| `value_price_usd` | 8,043 | 94.69% | Present mainly for value sets |
| `variation_desc` | 7,244 | 85.28% | Optional shade/finish description |
| `child_max_price` | 5,740 | 67.58% | Present only when product has child SKUs |
| `child_min_price` | 5,740 | 67.58% | Present only when product has child SKUs |
| `highlights` | 2,207 | 25.98% | Merchandising badges absent on ~1/4 of catalog |
| `size` | 1,631 | 19.20% | Often missing for multi-item sets or multi-variant items |
| `variation_value` | 1,598 | 18.81% | Absent for single-SKU products |
| `variation_type` | 1,444 | 17.00% | Absent for single-SKU products |
| `tertiary_category` | 990 | 11.66% | Broad categories without 3rd-tier taxonomy |
| `ingredients` | 945 | 11.13% | Mostly tools, brushes, gift sets, or unlabelled items |
| `rating` | 278 | 3.27% | Products with zero reviews |
| `reviews` | 278 | 3.27% | Products with zero reviews |
| `secondary_category` | 8 | 0.09% | 8 products lack a secondary category |
| All other 13 columns | 0 | 0.00% | Complete (`product_id`, `price_usd`, `primary_category`, etc.) |

### 3.2 Missing Values Across All Review CSVs (`n = 1,094,411`)

| Column | Missing Count | Missing % | Notes |
|---|---:|---:|---|
| `helpfulness` | 561,592 | 51.31% | **Structural NaN:** 100% of `NaN` rows have `total_feedback_count == 0` |
| `review_title` | 310,654 | 28.39% | Optional title field |
| `hair_color` | 226,768 | 20.72% | Optional reviewer profile attribute |
| `eye_color` | 209,628 | 19.15% | Optional reviewer profile attribute |
| `skin_tone` | 170,539 | 15.58% | Optional reviewer profile attribute |
| `is_recommended` | 167,988 | 15.35% | Older reviews predate Sephora's recommendation toggle |
| `skin_type` | 111,557 | 10.19% | Critical feature for personalisation; ~10.2% missing |
| `review_text` | 1,444 | 0.13% | Very rare empty review bodies |
| All other 11 columns | 0 | 0.00% | `author_id`, `rating`, `product_id`, `price_usd`, `submission_time`, etc. |

### 3.3 Duplicate & Referential Integrity Checks

- **`product_info.csv`:** `0` exact duplicate rows and `0` duplicate `product_id` values.
- **Review Files (incl. `Unnamed: 0`):** `0` exact duplicates within any individual file because `Unnamed: 0` is a per-file sequential row index (`0..N-1`).
- **Review Files (excl. `Unnamed: 0`):** **224 duplicate review rows** detected across the 1,094,411 records:
  - `reviews_0-250.csv`: 108 duplicates
  - `reviews_250-500.csv`: 42 duplicates
  - `reviews_500-750.csv`: 69 duplicates
  - `reviews_750-1250.csv`: 5 duplicates
  - `reviews_1250-end.csv`: 0 duplicates
- **Referential Integrity:** All `2,351` unique `product_id`s in the review files match `product_info.csv` (`0` orphan `product_id`s), and `price_usd` in review rows has **0 mismatches** against `product_info.csv`.
- **Review Count Sync Discrepancy:** Comparing `product_info['reviews']` to actual row counts in the review CSVs across the 2,351 reviewed products shows an exact match for **1,568 products (66.7%)**, while the remaining products differ slightly (mean difference `product_info - actual = -1.64`, median `0.0`, min `-97`, max `+1`), indicating the review shards capture slightly more recent/additional scraped rows for ~1/3 of products.

---

## 4. Product Categories & Identification of Facial Moisturisers

![Product Categories](eda_outputs/02_product_categories.png)

### 4.1 Primary & Skincare Categories

Across all **8,494** products in `product_info.csv`:
- `Skincare`: **2,420** (28.49%) — largest category and the **only** category with customer reviews in the 5 review CSVs (`2,351` products reviewed; `69` with zero reviews).
- `Makeup`: **2,369** (27.89%)
- `Hair`: **1,464** (17.24%)
- `Fragrance`: **1,432** (16.86%)
- `Bath & Body`: **405** (4.77%)
- `Mini Size`: **288** (3.39%)
- `Men`: **60** (0.71%)
- `Tools & Brushes`: **52** (0.61%)
- `Gifts`: **4** (0.05%)

Within `Skincare` (`n = 2,420`), `secondary_category` is led by **Moisturizers (551)**, followed by `Treatments` (466), `Cleansers` (361), `Value & Gift Sets` (196), `Eye Care` (186), `Masks` (166), `Mini Size` (112), `Sunscreen` (108), `High Tech Tools` (80), `Wellness` (79), `Lip Balms & Treatments` (61), `Self Tanners` (53), and `Shop by Concern` (1).

### 4.2 Facial Moisturisers Breakdown

![Moisturizer Subcategories](eda_outputs/03_moisturizer_subcategories.png)

Using `primary_category`, `secondary_category`, and `tertiary_category`, facial moisturisers can be defined cleanly at two levels of granularity, alongside adjacent catalog segments that must be carefully separated in future preprocessing:

1. **Core Facial Moisturisers (`primary == 'Skincare'`, `secondary == 'Moisturizers'`):** **551 products** (`538` reviewed in `product_info` & review CSVs). Subdivided by `tertiary_category`:
   - `Moisturizers` (core facial creams/gels/lotions): **386** (70.05%) — *377 reviewed, 206,124 review rows*
   - `Mists & Essences`: **67** (12.16%) — *63 reviewed*
   - `Face Oils`: **66** (11.98%) — *66 reviewed*
   - `Night Creams`: **17** (3.09%) — *17 reviewed*
   - `Decollete & Neck Creams`: **10** (1.81%) — *10 reviewed*
   - `BB & CC Creams`: **4** (0.73%) — *4 reviewed*
   - `NaN` (`P505209` *Barrier Culture Moisturizer with Niacinamide & Squalane* by The Nue Co.): **1** (0.18%) — *1 reviewed*
2. **Adjacent Moisturiser-Related Categories (Outside `Skincare > Moisturizers`):**
   - `Bath & Body > Body Moisturizers`: **220 products** — body lotions, body oils, hand/foot creams (**not facial moisturisers** and **0 rows in review CSVs**).
   - `Skincare > Mini Size`: **112 products** (of which **26** match facial cream/moisturizer/lotion keywords in `product_name`, e.g., travel-size versions of full-size moisturisers).
   - `Men > Skincare > Moisturizer & Treatments`: **15 products** — contains some men's facial moisturisers alongside tonics, serums, and resurfacing pads; has **0 rows in review CSVs** because `primary_category == 'Men'`.

**Key Modeling Implication:** Because the review CSVs only cover `primary_category == 'Skincare'`, `Skincare > Moisturizers` (`551` products; `538` with reviews totaling `297,399` review rows) is the primary facial moisturiser universe—while future filtering can optionally narrow to `tertiary_category in {'Moisturizers', 'Night Creams', NaN}` (`404` products) depending on whether Face Oils, Mists & Essences, Neck Creams, and BB/CC Creams should be excluded.

---

## 5. Price, Rating, Loves & Brand Analysis (Moisturizers)

![Price Distributions](eda_outputs/04_price_distributions.png)

### 5.1 Price & Engagement Summary Statistics

| Segment | Count | Price Mean (USD) | Price Median (USD) | Price Range (USD) | Rating Mean | Rating Median | Reviews Mean | Reviews Median |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **All Sephora Products** | 8,494 | $51.66 | $35.00 | $3.00 – $1,900.00 | 4.1945 | 4.2894 | 448.55 | 122.0 |
| **All Skincare** | 2,420 | — | — | — | — | — | — | — |
| **Moisturizers (Secondary)** | 551 | $73.20 | $58.00 | $7.00 – $400.00 | 4.2774 | 4.3371 | 550.98 | 203.5 |
| **Facial Moisturizers (Tertiary)** | 386 | $77.40 | $59.00 | $7.99 – $400.00 | 4.2612 | 4.3233 | 544.76 | 194.0 |
| **Face Oils** | 66 | $62.25 | $60.00 | $7.50 – $270.00 | 4.4023 | 4.3971 | 631.77 | 271.0 |
| **Mists & Essences** | 67 | $64.13 | $45.00 | $7.00 – $315.00 | 4.2924 | 4.3932 | 502.06 | 139.0 |
| **Night Creams** | 17 | $61.76 | $60.00 | $18.00 – $125.00 | 4.2951 | 4.3159 | 523.29 | 402.0 |
| **Decollete & Neck Creams** | 10 | $75.20 | $79.00 | $15.00 – $112.00 | 4.0238 | 3.9641 | 96.00 | 75.0 |
| **BB & CC Creams** | 4 | $46.00 | $44.00 | $44.00 – $52.00 | 3.8899 | 3.9182 | 1,966.25 | 1,014.5 |

Moisturizers are substantially higher-priced than the overall Sephora catalog (median **$58.00** vs. **$35.00**, mean **$73.20** vs. **$51.66**), with luxury outliers up to **$400.00** (*SK-II Ultimate Revival Cream*, *La Mer Crème de la Mer*, *Dr. Barbara Sturm Super Anti-Aging Night/Face Cream*).

![Ratings vs Price and Loves](eda_outputs/05_ratings_vs_price_loves.png)

### 5.2 Spearman Correlations (`Moisturizers`, `n = 551`)

- `reviews` vs. `loves_count`: **+0.6881** (strong positive popularity correlation)
- `price_usd` vs. `loves_count`: **-0.3204** (higher-priced luxury moisturisers accumulate fewer wish-list "loves")
- `price_usd` vs. `reviews`: **-0.1590** (higher-priced items receive slightly fewer reviews)
- `price_usd` vs. `rating`: **+0.1384** (very weak positive correlation—paying more does not guarantee much higher ratings)
- `rating` vs. `reviews`: **+0.1032**

### 5.3 Top Brands & Most-Reviewed Moisturisers

![Top Moisturizer Brands](eda_outputs/06_top_brands_moisturizers.png)

- **Top Brands by Moisturizer SKU Count:** `CLINIQUE` (25), `Shiseido` (16), `Origins` (15), `Caudalie` (14), `Clarins` (14), `Kiehl's Since 1851` (14), `Tatcha` (13), `Algenist` (12), `Dr. Barbara Sturm` (12), `Estée Lauder` (12).
- **Top 5 Most-Reviewed Moisturizers (`product_info.csv`):**
  1. *100 percent Pure Argan Oil* (Josie Maran, Face Oils, $49) — **7,763 reviews**, rating **4.50**
  2. *Ultra Repair Cream Intense Hydration* (First Aid Beauty, Moisturizers, $38) — **7,539 reviews**, rating **4.52**
  3. *The True Cream Aqua Bomb* (belif, Moisturizers, $38) — **7,292 reviews**, rating **4.48**
  4. *Protini Polypeptide Firming Refillable Moisturizer* (Drunk Elephant, Moisturizers, $68) — **6,048 reviews**, rating **3.96** (`411,372` loves—highest loves in Moisturizers)
  5. *Cicapair Tiger Grass Color Correcting Treatment SPF 30* (Dr. Jart+, BB & CC Creams, $52) — **5,309 reviews**, rating **3.99**

---

## 6. Ingredient & Product Highlights Analysis

![Ingredients Analysis](eda_outputs/07_ingredients_analysis.png)

### 6.1 Ingredient Coverage & Complexity
- **539 of 551** Moisturizers (**97.82%**) have populated `ingredients` lists; **12 products** (2.18%) are missing ingredient strings.
- Across the 539 Moisturizers with ingredient data, parsed ingredient count averages **38.96** (median **39**, IQR **26–50**, min **1**, max **132**).
- Note on formatting: `ingredients` is stored as a stringified Python list (often a single long comma-separated string, or multiple strings for multi-component sets/kits), with inconsistent naming conventions for water (`Water`, `Aqua`, `Water/Aqua/Eau`, `Water (Aqua, Eau)`) and occasional trailing footnotes/annotations (`*`, `**`, section headers ending in `:`).

### 6.2 Most Common Ingredients in Moisturizers (`n = 539` with data; `%` of all 551 shown in chart)
- **Base / Solvents & Humectants:** `Water / Aqua / Eau` (444 exact-normalized; 479 via broad regex), `Glycerin` (431), `Butylene Glycol` (282), `Sodium Hyaluronate` (241), `Propanediol` (188)
- **Preservatives & pH Adjusters:** `Phenoxyethanol` (304), `Citric Acid` (244), `Ethylhexylglycerin` (210), `Potassium Sorbate` (175), `Sodium Benzoate` (170), `Sodium Hydroxide` (154)
- **Emollients, Silicones & Antioxidants:** `Tocopherol` (283), `Dimethicone` (222), `Xanthan Gum` (209), `Caprylic/Capric Triglyceride` (202), `Caprylyl Glycol` (198), `Tocopheryl Acetate` (186), `Squalane` (172)
- **Fragrance Components (Potential Sensitizers):** `Linalool` (163), `Limonene` (159)

### 6.3 Sephora Product `highlights` Tags (`470 / 551` tagged = 85.3%)

![Highlights Analysis](eda_outputs/08_highlights_analysis.png)

The `highlights` column provides structured marketing/efficacy labels highly relevant to cold-start recommendation:
- **Concerns & Benefits:** `Good for: Dryness` (208), `Good for: Anti-Aging` (166), `Good for: Dullness/Uneven Texture` (161), `Hydrating` (140), `Good for: Loss of firmness` (124), `Good for: Redness` (44), `Good for: Pores` (38)
- **Explicit Skin-Type Suitability Badges:** `Best for Dry, Combo, Normal Skin` (107), `Best for Oily, Combo, Normal Skin` (61), `Best for Dry Skin` (44)
- **Clean / Formulation Badges:** `Clean at Sephora` (158), `Vegan` (155), `Cruelty-Free` (116), `Hyaluronic Acid` (115), `Without Parabens` (96), `Clean + Planet Positive` (84), `Fragrance Free` (70), `Vitamin C` (46)

---

## 7. Customer Review Distributions, Temporal Trends & Skin-Type Analysis

![Review Shards and Temporal Trend](eda_outputs/09_reviews_file_and_temporal.png)

### 7.1 Review Volume Over Time & Across Shards
- **Shard Distribution:** Moisturizer reviews appear across all 5 shards in proportion to product popularity: `reviews_0-250.csv` (**179,120** rows), `reviews_250-500.csv` (**50,589**), `reviews_500-750.csv` (**28,946**), `reviews_750-1250.csv` (**27,999**), and `reviews_1250-end.csv` (**10,745**), totaling **297,399** Moisturizer reviews.
- **Temporal Trend:** Review volume grew steadily from 2008 (`401` Moisturizer reviews) to a peak in **2020–2022** (`47,275` in 2020, `56,487` in 2021, `56,292` in 2022), with `12,398` partial-year reviews captured through `2023-03-21`.
- **Author Behavior (Moisturizers):** **202,152 unique authors** wrote the `297,399` Moisturizer reviews (mean **1.47** reviews/author, median **1.0**, max **83**). **49,340 authors (24.41%)** reviewed more than one moisturiser, enabling user-based/collaborative signals for repeat reviewers while highlighting sparsity for single-review users.

### 7.2 Skin-Type & Demographic Distributions (Moisturizer Reviews, `n = 297,399`)

![Skin Type and Demographics](eda_outputs/10_skin_type_and_demographics.png)

| Skin Type | Review Count | Share (%) | Mean Star Rating | Recommendation Rate (`is_recommended == 1`) | Valid `is_recommended` Count |
|---|---:|---:|---:|---:|---:|
| `combination` | 143,896 | 48.38% | 4.3276 | 85.01% | 131,862 |
| `dry` | 55,259 | 18.58% | 4.3113 | 84.14% | 50,655 |
| `normal` | 34,755 | 11.69% | 4.3219 | 84.70% | 32,091 |
| `Missing` (`NaN`) | 34,054 | 11.45% | 4.3177 | 83.70% | 4,951 |
| `oily` | 29,435 | 9.90% | 4.2726 | 83.63% | 26,987 |

- **Class Imbalance in Skin Type:** `combination` accounts for nearly half of all Moisturizer reviews (**48.38%**), roughly 4.9× more than `oily` (**9.90%**).
- **Subtle Rating Differences:** `oily` skin reviewers rate moisturisers slightly lower (**4.2726** vs. **4.3276** for `combination`) and recommend slightly less often (**83.63%** vs. **85.01%**), consistent with heavier cream formulations being less universally suited to oily skin.
- **Skin Tone Skew:** Lighter skin tones (`light` 24.1%, `fair` 18.9%, `lightMedium` 17.4%, `fairLight` 5.2%) heavily outnumber deeper skin tones (`medium` 6.2%, `mediumTan` 5.4%, `tan` 2.8%, `deep` 1.6%, `rich` 0.4%, `dark` 0.06%), with `17.5%` missing (`52,085` rows).

### 7.3 Rating Skew, Recommendation & Review Text / Helpfulness

![Rating and Recommendation](eda_outputs/11_rating_and_recommendation_moisturizers.png)

- **Star Rating Skew (Moisturizers):**
  - 5 stars: **190,112** (63.92%)
  - 4 stars: **55,618** (18.70%)
  - 3 stars: **22,464** (7.55%)
  - 2 stars: **14,346** (4.82%)
  - 1 star: **14,859** (5.00%)
- **Recommendation (`is_recommended`):** `208,610` positive (`1.0`), `37,936` negative (`0.0`), and `50,853` missing (`NaN` — 17.10%).

![Review Text and Helpfulness](eda_outputs/12_review_text_and_helpfulness.png)

- **Review Text Length:** Across `297,114` non-null Moisturizer review texts, character length averages **333.6 chars** (median **274**, IQR **182–418**, min **16**, max **4,990**). Lower-rated reviews (1–3 stars) tend to be slightly longer/more detailed than 5-star reviews.
- **Helpfulness:** Among the **132,150** Moisturizer reviews that received community feedback (`total_feedback_count > 0`), `helpfulness` averages **0.7724** (median **0.9333**, 25th percentile **0.6667**).

---

## 8. Limitations, Data Quality Risks & Recommendations for Next Phase

1. **Reviews Exist Only for `Skincare`:** The 5 review CSVs cover 2,351 Skincare products (`0` Makeup, Hair, Men, or Bath & Body reviews). Any product outside `primary_category == 'Skincare'` cannot be modeled with historical customer reviews.
2. **Subcategory Ambiguity Inside `Moisturizers`:** `secondary_category == 'Moisturizers'` (`551` products) bundles `Mists & Essences` (67), `Face Oils` (66), `Decollete & Neck Creams` (10), and `BB & CC Creams` (4) alongside `Moisturizers` (386) and `Night Creams` (17). In Phase 3 (Data Cleaning), we should decide explicitly whether to target all `551` products or filter to core facial creams/moisturisers (`tertiary_category in {'Moisturizers', 'Night Creams', NaN}`). Also, 13 of the 551 products have `0` reviews (cold-start products requiring content-based features like `ingredients` and `highlights`).
3. **Duplicate Reviews (`224` rows):** Excluding the per-file `Unnamed: 0` index column reveals 224 duplicate review records that should be deduplicated during Phase 3 preprocessing.
4. **Strong Positive & Demographic Skew:** ~82.6% of Moisturizer reviews are 4–5 stars and ~48.4% come from `combination` skin, creating severe class imbalance for rating prediction and potential popularity/skin-type bias in collaborative filtering.
5. **Ingredient & Highlight String Parsing Needed:** `ingredients` and `highlights` are stored as Python-list strings with inconsistent INCI formatting (`Water` vs `Aqua (Water, Eau)` vs multi-part kit headers) and 12 Moisturizers lack ingredients entirely.
6. **Sparse `author_id` History & Non-Numeric IDs:** 64 rows across all reviews have non-numeric `author_id` strings (do not cast blindly to `int64`). Most authors in Moisturizers (`75.6%`) have only 1 review, meaning hybrid content + review-sentiment + collaborative approaches will outperform pure collaborative filtering.
7. **Promotional / Incentivized Review Bias:** Manual inspection of sample rows confirmed Sephora includes gifted/incentivized reviews (e.g., *"This was gifted... in exchange for an honest review"*), which may inflate ratings and recommendation rates.
8. **Missing `skin_type` (11.45% in Moisturizers) & `is_recommended` (17.10%):** Models relying on `skin_type` must either handle an explicit `"Unknown"` category or filter appropriately, and `is_recommended` missingness should not be imputed as `0`.

---

*End of Phase 2 EDA Report. No original files in `dataset/raw/` were modified, no records were deleted, and no ML models have been trained yet.*
