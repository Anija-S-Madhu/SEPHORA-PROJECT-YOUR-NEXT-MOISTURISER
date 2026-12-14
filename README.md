# SEPHORA – Predict Your Next Moisturiser

> **Care That Feels Like You.**

An end-to-end, AI/ML-powered personalised facial moisturiser recommendation web application built on real Sephora catalog metadata and verified customer review data. The platform combines multi-block content similarity (ingredients, highlights, explicit skin suitability, and price tiers) with leak-free training review signals inside a modular Flask REST backend, SQLite user persistence layer, and responsive frontend featuring verified product packaging galleries.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Project Objectives](#2-project-objectives)
3. [Key Features & Functionalities](#3-key-features--functionalities)
4. [Technologies & Libraries Used](#4-technologies--libraries-used)
5. [Dataset Description](#5-dataset-description)
6. [Data Preprocessing & Feature Engineering](#6-data-preprocessing--feature-engineering)
7. [ML Recommendation Methodology](#7-ml-recommendation-methodology)
8. [Model Evaluation & Testing Results](#8-model-evaluation--testing-results)
9. [System Architecture](#9-system-architecture)
10. [Project Folder Structure](#10-project-folder-structure)
11. [Installation & Execution Instructions (Windows)](#11-installation--execution-instructions-windows)
12. [Application Screenshots](#12-application-screenshots)
13. [API Documentation](#13-api-documentation)
14. [Authentication & Database Details](#14-authentication--database-details)
15. [Future Improvements](#15-future-improvements)
16. [Author & GitHub Information](#16-author--github-information)

---

## 1. Project Overview & Problem Statement

Choosing a suitable facial moisturiser is difficult for shoppers because product catalogues contain hundreds of formulations with dense INCI ingredient lists, overlapping marketing claims, wide price ranges, and tens of thousands of mixed reviews.

Most basic filtering tools either sort strictly by global popularity (creating a popularity trap that ignores ingredient compatibility, budget limits, and unreviewed launches) or fail to separate brand-stated product suitability from reviewer-reported skin types.

**SEPHORA – Predict Your Next Moisturiser** solves this with a transparent hybrid machine learning pipeline trained on historical Sephora skincare data, exposed through a Flask REST API and a multi-step skincare discovery interface.

> **Scope & Transparency Boundary:** Recommendations rank products based on historical product metadata, normalised INCI ingredients, and training-split customer review signals. The system does **not** predict actual future purchases and does **not** provide medical or dermatological advice. All INR (`₹`) prices are converted from USD using a fixed illustrative rate (`1 USD = ₹85.00`), which is **not** a live exchange rate and does **not** represent verified Indian retail prices.

---

## 2. Project Objectives

- Isolate and clean the facial moisturiser catalog cleanly without modifying raw datasets or fabricating missing attributes.
- Engineer separate intrinsic product features and leak-free customer review features across **all 404 facial moisturisers**, retaining unreviewed cold-start products.
- Build and validate a reproducible hybrid recommender (`Content-Based Cosine Similarity` + `Bayesian-Smoothed Review Signals`) with dual pathways for **new users** and **existing users**.
- Serve real-time personalised rankings over a Flask API with strict INR (`₹`) budget filtering, preferred ingredient boosting, and avoided-ingredient safety exclusions.
- Provide persistent user accounts backed by SQLite with salted password hashing and strict per-user data isolation.
- Enrich product cards and product detail pages with locally cached, hash-deduplicated, variant-verified packaging photography.

---

## 3. Key Features & Functionalities

- **Guided 5-Step Skin Profile Wizard (`#/quiz`):**
  - **Skin Type Selection:** Dry, Oily, Combination, or Normal.
  - **INR Budget Filtering (`₹`):** Custom range and quick presets bounded to dataset pricing (`₹679.15 – ₹34,000.00`).
  - **Preferred Ingredients Selector:** Dynamically populated from the normalised 2,574-ingredient vocabulary (`GET /api/filters`).
  - **Avoided Ingredients Exclusion:** Excludes products containing unwanted ingredients (e.g., Fragrance, Parabens, Dimethicone) and conservatively excludes products whose ingredient list is missing from the dataset.
  - **Existing-User Seed Selection:** Allows users to select previously liked moisturisers to trigger the Validation-Tuned Hybrid pathway.
- **Dual ML Recommendation Workflows:**
  - **New Users:** Skin-Aware Hybrid balancing formulation content, Bayesian review quality, explicit Sephora skin badges, and historical skin-type feedback.
  - **Existing Users:** Validation-Tuned Hybrid weighted at `45%` multi-block Content Similarity and `55%` Training Review Quality.
- **Full Product Explorer (`#/discover`), Details (`#/product/<id>`), and Comparison (`#/compare`):**
  - Search, explicit skin-type filtering, INR (`₹`) budget capping, pagination, sorting, content-similar alternatives (`GET /api/products/<id>/similar`), side-by-side comparison of up to 4 moisturisers, and customer review breakdowns by skin type.
- **Verified Product Packaging Galleries:**
  - **371 / 404 (91.8%)** moisturisers include verified local photography (**114** with interactive two-image galleries on Product Details; **257** with a verified main photograph; **33** retained on a neutral monogram fallback rather than reusing unrelated images).
- **Persistent User Accounts & Per-User Isolation (`#/login`, `#/signup`, `#/saved`):**
  - Account creation, session login/logout, saved favourites, saved preferences, and recommendation query history isolated per authenticated user in SQLite.

---

## 4. Technologies & Libraries Used

| Layer | Technologies & Versions (`requirements.txt` / Runtime) |
|---|---|
| **Language** | Python 3.12+, Vanilla ES6 JavaScript Modules, HTML5, CSS3 |
| **Backend & Auth** | `Flask==3.1.3`, `Werkzeug` (`generate_password_hash` / `check_password_hash`), SQLite (`sqlite3`, WAL mode) |
| **Data Processing & ML** | `pandas==3.0.5`, `numpy==2.5.1`, `scikit-learn==1.9.0` (`TfidfVectorizer`, `cosine_similarity`, `normalize`), `scipy==1.18.0` |
| **EDA & Visualisation** | `matplotlib==3.11.0`, `seaborn==0.13.2` |
| **Image Verification** | `Pillow` (`PIL` validation, resolution checks, optimization), `hashlib` (SHA-256 deduplication) |
| **Testing** | Python `unittest` (`30` automated unit/integration tests across 4 suites) |

---

## 5. Dataset Description

Built from the Sephora Products and Skincare Reviews raw dataset located in `dataset/raw/` (**unmodified**):

| Stage / File | Records | Details |
|---|---:|---|
| **Original Raw Product Catalog (`product_info.csv`)** | **8,494** | Full Sephora product catalog across all beauty categories (32 cleaned columns retained in `cleaned_products.csv`) |
| **Original Raw Customer Reviews (5 CSV shards)** | **1,094,411** | `reviews_0-250.csv`, `reviews_250-500.csv`, `reviews_500-750.csv`, `reviews_750-1250.csv`, `reviews_1250-end.csv` |
| **Scoped Facial Moisturisers (`moisturisers.csv`)** | **404** | Filtered to `primary_category = Skincare`, `secondary_category = Moisturizers`, `tertiary_category` in `Moisturizers` (386), `Night Creams` (17), plus `P505209` (1 missing tertiary); excludes Face Oils (66), Mists & Essences (67), Decollete & Neck Creams (10), and BB & CC Creams (4) |
| **Cleaned Moisturiser Reviews (`cleaned_reviews.csv`)** | **214,942** | Joined on `product_id` across **156,354** unique authors and **395** reviewed products (**97** duplicate reviews removed) |
| **Cold-Start Products** | **9** | Unreviewed launches retained across all datasets and recommendation pipelines (`has_reviews = 0`) |
| **Brands & Normalised Ingredients** | **92 brands · 2,574 INCI tokens** | Among 399 products with ingredients (`5` missing); mean `43.82`, median `43.0` (range `9–103`) ingredients per product |
| **Price Range (`usd_to_inr_rate = 85.0`, illustrative estimate)** | **₹679.15 – ₹34,000.00** | USD `$7.99 – $400.00`; illustrative converted INR median **₹5,015.00**, mean **₹6,520.69** (fixed static rate, not a live exchange rate) |

---

## 6. Data Preprocessing & Feature Engineering

### Phase 3: Preprocessing ([preprocessing_report.md](dataset/processed/preprocessing_report.md))
- Streamed all 1,094,411 raw review rows in 100,000-row chunks (`usecols` pruning unnecessary index columns), preserving `product_id` and `author_id` as strings.
- Preserved genuine missing values (`NaN`) without imputing ratings or helpfulness with `0`.
- Deduplicated re-scraped review records (`97` total duplicates removed) while keeping `skin_type` (`combination` 50.08%, `dry` 19.34%, `normal` 12.20%, `oily` 10.21%, missing 8.17%), `skin_tone`, and `is_recommended`.
- Normalised INCI ingredient tokens (`ingredients_normalized`), standardized water variants to `water (aqua/eau)`, cleaned `highlights_clean`, generated NLP-ready `review_text_clean`, and converted USD prices to illustrative `price_inr` using a fixed static conversion rate (`1 USD = ₹85.00`, not a live exchange rate).

### Phase 4: Feature Engineering ([phase4_feature_engineering.py](notebooks/phase4_feature_engineering.py), [feature_engineering_report.md](dataset/processed/features/feature_engineering_report.md))
- **Intrinsic Product Features (`product_features.csv` — `404 × 102`):** Strictly separated from review targets; contains USD/INR prices, quartile `price_tier`, log/z-score/min-max/percentile price metrics, `size_ml_approx`, `price_per_ml_inr`, top-25 ingredient binary indicators, 10 active ingredient family flags (`hyaluronic`, `niacinamide`, `ceramide`, `squalane`, `peptides`, `vitamin_c`, `aha_bha`, `retinoid`, `fragrance_parfum`, `silicones`), 26 `hl_*` highlight indicators, `explicit_suitable_{dry,oily,combination,normal}` extracted strictly from `"Best for ... Skin"` badges (`185` tagged; `219` preserved `<NA>`), and `content_text`.
- **Ingredient Vocabulary (`ingredient_vocabulary.csv` — `2,574 × 7`):** Frequency, share %, and smooth IDF weights across the 399 ingredient-bearing products.
- **Leak-Safe Review Function (`compute_product_review_features`):** Exposes reusable per-split computation so Phase 5 calculates Bayesian ratings, recommendation %, and deterministic lexicon sentiment (`r = 0.4811` vs rating) strictly on training reviews.

---

## 7. ML Recommendation Methodology

Implemented in [phase5_recommendation_model.py](notebooks/phase5_recommendation_model.py), saved in `models/content_based_model.pkl` + `models/recommendation_metadata.json`, and served by `backend/recommendation_service.py`:

### 7.1 Multi-Block Content-Based Model (`404 × 7,585` Sparse Matrix)
Each product is represented as an L2-normalized weighted concatenation scored with **cosine similarity**:
1. **Product Content TF-IDF (`weight = 1.0`):** 1–2 gram `TfidfVectorizer` (`sublinear_tf=True`, `min_df=2`, `max_features=5000`) over `content_text`.
2. **Ingredient TF-IDF (`weight = 1.2`):** Unigram `TfidfVectorizer` over atomic INCI tokens.
3. **Highlights & Explicit Skin Suitability (`weight = 0.9`):** 26 `hl_*` indicators, `is_night_cream`, and 4 explicit suitability flags.
4. **Frequent Ingredients & Active Families (`weight = 0.8`):** Top-25 ingredient indicators and 10 formulation family flags.
5. **Scaled Price Vector (`weight = 0.35`):** Min-max scaled price and `log_price_usd`.

For users with liked products, positive items build a weighted similarity centroid (4★ `= 1.0`, 5★ `= 1.5`), minus a mild penalty (`0.15×`) for low-rated seeds during training evaluation.

### 7.2 Training-Split Review Quality Signal
Computed exclusively on `train_reviews` (`172,113` rows across `394` reviewed products; `10` training-split cold-start items preserved as `NaN`):
- Bayesian-smoothed rating (`m = 20.0`, train mean `4.3264`) — `45%`
- Normalized log review count — `25%`
- Recommendation percentage (non-null `is_recommended`, train mean `85.05%`) — `15%`
- Normalized lexicon review sentiment score — `15%`

### 7.3 Hybrid Scoring & Runtime Filters
Hybrid scoring renormalizes weights over non-`NaN` components so cold-start products remain eligible without invented review scores:
- **Existing-User Pathway (`tuned_hybrid_weights`):** `w_content = 0.45`, `w_review = 0.55`
- **New-User Pathway (Skin-Aware Reference):** `w_content = 0.42`, `w_review = 0.50`, `w_skin_explicit = 0.03`, `w_skin_cust = 0.05`
- **Post-Scoring Constraints:** Hard INR (`₹`) budget range filter (`min_budget <= price_inr <= max_budget`), avoided-ingredient exclusion (including unknown-ingredient guard), and preferred-ingredient relevance blending (`60%` synonym/exact match + `40%` `ingredient_tfidf_vectorizer` cosine similarity).

---

## 8. Model Evaluation & Testing Results

### 8.1 Offline Chronological Evaluation ([recommendation_evaluation_report.md](reports/recommendation_evaluation_report.md))
Evaluated on a deterministic chronological within-user split (`RANDOM_SEED = 42`):
- **Train Split:** `172,113` rows (all `124,207` single-review users + earliest history of multi-review users)
- **Validation Split:** `10,614` rows (`8,393` eligible positive queries for hyperparameter grid search)
- **Held-Out Test Split:** `32,147` rows (**`23,962`** eligible positive queries with held-out `rating >= 4` and `>= 1` positive training seed; `0` user-item overlap across splits — see [Section 6 of recommendation_evaluation_report.md](reports/recommendation_evaluation_report.md#6-post-phase-5-audit-verification-notes) for the reconciliation showing why canonical artifacts verify `23,962` vs an earlier pre-split exploratory count of `23,959`)

| Model Configuration | `Precision@5` | `Recall@5` | `NDCG@5` | `Coverage@5` | `Precision@10` | `Recall@10` | `NDCG@10` | `Coverage@10` | `Recall@20` | `NDCG@20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Content-Based Model** (`1.0, 0, 0, 0`) | 0.05505 | 0.27527 | 0.25616 | 0.9653 (390) | 0.02947 | 0.29472 | 0.26250 | **0.9901 (400)** | 0.32264 | 0.26951 |
| **Review / Popularity Baseline** (`0, 1.0, 0, 0`) | 0.01958 | 0.09791 | 0.05691 | 0.0297 (12) | 0.01665 | 0.16647 | 0.08028 | 0.0446 (18) | 0.23279 | 0.09731 |
| **Hybrid (Validation-Tuned)** (`0.45, 0.55, 0, 0`) | 0.05904 | 0.29518 | 0.26616 | 0.6485 (262) | **0.03395** | **0.33950** | **0.28037** | 0.7054 (285) | **0.40068** | **0.29583** |
| **Hybrid (Skin-Aware Ref.)** (`0.42, 0.50, 0.03, 0.05`) | **0.05914** | **0.29568** | **0.26653** | 0.6485 (262) | 0.03352 | 0.33516 | 0.27940 | 0.7054 (285) | 0.38069 | 0.29078 |

- The **Validation-Tuned Hybrid Model** outperforms Content-Only by **+6.81% NDCG@10** and **+15.19% Recall@10**, and outperforms the Popularity baseline by **+249.2% NDCG@10**, while expanding `@10` catalog diversity from **18 products (4.46%)** to **285 products (70.54%)**.

### 8.2 Product Image Coverage & End-to-End QA ([phase9_image_recovery_report.md](reports/phase9_image_recovery_report.md), [final_end_to_end_qa_report.md](reports/final_end_to_end_qa_report.md))
- **Image Asset Verification (`404` products):** **371 / 404 (91.8%)** verified (**114** dual-image gallery products, **257** single-image products, **33** neutral fallback SKUs) across **485** globally unique SHA-256 local files (`30.14 MB`).
- **Automated Test Suite (`python -m unittest discover -s tests -v`):** **30/30 passed in 7.130s (`OK`)** across Phase 6 Backend (`15/15`), Phase 7 Frontend (`5/5`), Phase 8 Auth/SQLite (`5/5`), and Product Image Integrity (`5/5`).
- **Live Server & Isolated End-to-End QA (`16/16` checks passed):** Verified HTTP `200` on all 485 product images, registration/login/logout, per-user SQLite isolation, `Dry`/`Oily`/`Combination`/`Normal` ML outputs, and INR (`₹`) budget & ingredient exclusions.

---

## 9. System Architecture

![SEPHORA — Predict Your Next Moisturiser System Architecture](docs/architecture.png)

> Full architectural breakdown, runtime request lifecycles, and database schemas: [docs/architecture.md](docs/architecture.md) · Deep-dive ML methodology & evaluation proofs: [docs/ml_methodology.md](docs/ml_methodology.md)

```mermaid
flowchart TD
    UI["Browser / Responsive SPA (frontend/index.html, css/styles.css, js/*.js)"]
    API["Flask REST API & Auth Layer (backend/app.py)"]
    Routes["Catalog & ML Routes (backend/routes.py)"]
    AuthRoutes["Auth & User Isolation Routes (backend/auth_routes.py)"]
    Validators["Input & Budget Validators (backend/validators.py)"]
    RecSvc["RecommendationService (backend/recommendation_service.py)"]
    DBMgr["DatabaseManager - SQLite WAL (backend/database.py)"]
    MLBundle["Startup-Cached ML Bundle (backend/model_loader.py -> models/*.pkl, .json, dataset/processed/*.csv)"]
    SQLiteDB["SQLite Database (database/sephora_app.db: users, saved_products, user_preferences, recommendation_history)"]

    UI -->|"JSON Fetch + HttpOnly Session Cookie"| API
    API --> Routes
    API --> AuthRoutes
    Routes --> Validators
    Routes --> RecSvc
    AuthRoutes --> DBMgr
    RecSvc --> MLBundle
    DBMgr --> SQLiteDB
```

---

## 10. Project Folder Structure

```text
SEPHORA-PROJECT-YOUR-NEXT-MOISTURISER/
├── backend/
│   ├── __init__.py
│   ├── app.py                        # Flask app factory, CORS, static SPA serving, error handlers
│   ├── auth_routes.py                # /api/auth/* and per-user isolated /api/user/* endpoints
│   ├── config.py                     # Path & ML hyperparameter config (usd_to_inr_rate = 85.0, illustrative)
│   ├── database.py                   # Thread-safe SQLite DatabaseManager + secret key persistence
│   ├── model_loader.py               # Startup loader for Phase 5 pickle, metadata, & processed CSVs
│   ├── recommendation_service.py     # Filtering, hybrid ranking, ingredient matching, product API
│   ├── routes.py                     # /api/health, /api/products, /api/filters, /api/recommendations
│   └── validators.py                 # Input schema & query parameter validators
├── database/                         # Gitignored runtime SQLite DB (auto-initialized on startup)
├── dataset/
│   ├── raw/                          # Gitignored original Kaggle/Sephora CSVs (unmodified locally)
│   └── processed/                    # moisturisers.csv, preprocessing_report.md (large review CSV gitignored)
│       └── features/                 # product_features.csv, product_review_features.csv, ingredient_vocabulary.csv
├── docs/
│   ├── architecture.md               # End-to-end layered architecture & request flow specification
│   ├── architecture.png              # High-resolution SEPHORA system architecture diagram
│   └── ml_methodology.md             # 18-section ML & evaluation methodology documentation
├── frontend/
│   ├── index.html                    # SPA shell, header navigation, mobile drawer, footer
│   ├── css/styles.css                # Sephora palette (#F8F4EF, #E8C8C5, #D8C3A5, #C99596, #FFFEFC, #493A36)
│   ├── assets/images/                # hero-sephora.jpg, login-skincare.jpg, product_image_manifest.json, products/
│   └── js/
│       ├── api.js                    # Centralized fetch client with session cookies
│       ├── components.js             # Cards, monograph fallbacks, and dual-image detail gallery
│       ├── main.js                   # Hash router & session UI synchronization
│       ├── productImages.js          # 371-product verified local packaging map
│       ├── state.js                  # Reactive client state synchronized with SQLite session
│       └── pages/                    # home.js, quiz.js, results.js, productDetail.js, compare.js, auth.js, about.js
├── models/
│   ├── content_based_model.pkl       # L2-normalized multi-block sparse similarity bundle
│   └── recommendation_metadata.json  # Split counts, weights, validation & test metrics
├── notebooks/
│   ├── EDA_Report.md & eda_outputs/  # 12 Phase 2 exploratory plots & report
│   ├── phase4_feature_engineering.py # Reproducible feature extraction + train-only review aggregator
│   ├── phase5_recommendation_model.py# Chronological split, TF-IDF + hybrid training pipeline
│   └── phase5_evaluation.py          # Held-out test evaluation & cold-start verification
├── reports/                          # Phase 5–9 & Final End-to-End QA markdown reports
├── tests/
│   ├── test_phase6_backend.py        # Backend API, filters, cold-start, & model failure tests (15)
│   ├── test_phase7_frontend.py       # Static serving, palette, & asset authenticity tests (5)
│   ├── test_phase8_auth_db.py        # Auth hashing, isolation, & persistence tests (5)
│   └── test_product_images.py        # 404-product manifest, SHA-256 uniqueness, & image serving tests (5)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 11. Installation & Execution Instructions (Windows)

### Prerequisites
- Python **3.10+** (verified on Python 3.12 on Windows)
- `pip`

### 1. Clone & Set Up Virtual Environment (PowerShell)
```powershell
git clone https://github.com/Anija-S-Madhu/SEPHORA-PROJECT-YOUR-NEXT-MOISTURISER.git
cd SEPHORA-PROJECT-YOUR-NEXT-MOISTURISER

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Verify ML Artifacts & Processed Datasets Exist
Ensure `models/content_based_model.pkl`, `models/recommendation_metadata.json`, `dataset/processed/moisturisers.csv`, and `dataset/processed/features/*.csv` are present in the repository. *(Raw Kaggle CSVs and the 169 MB `cleaned_reviews.csv` file are excluded via `.gitignore` to stay well under GitHub's 100 MB file-size limit; the Flask app and test suite run directly from the committed `models/` and `dataset/processed/` files.)*

### 3. Run the Application
```powershell
python -m backend.app
```
Open your browser and navigate to **`http://127.0.0.1:5000/`**. Flask serves both the REST APIs (`/api/*`) and the frontend SPA (`/`) from port `5000`.

### 4. Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```
Expected result: **30/30 tests passed (`OK`)**.

---

## 12. Application Screenshots

Add screenshots captured from a live local session (`http://127.0.0.1:5000/`) at the planned placeholder paths below once created:

| View | Planned Screenshot Path (Placeholder) | Description |
|---|---|---|
| **Homepage & Hero** | `docs/screenshots/01_homepage_hero.png` | Sephora editorial hero showcase, ingredient highlights, and quick actions |
| **Skin Profile Wizard** | `docs/screenshots/02_skin_profile_quiz.png` | 5-step guided selection for skin type, INR (`₹`) budget, loved/avoided ingredients, and seed products |
| **Recommendation Results** | `docs/screenshots/03_recommendation_results.png` | Personalised moisturiser cards with verified packaging photos, `₹` prices, and match scores |
| **Product Details Gallery** | `docs/screenshots/04_product_detail_gallery.png` | Interactive dual-image packaging viewer, customer skin breakdown, ingredients, and similar products |
| **Side-by-Side Comparison** | `docs/screenshots/05_compare_moisturisers.png` | Compare up to 4 moisturisers across price (`₹`), ratings, suitability tags, and top ingredients |
| **Login & Sign Up** | `docs/screenshots/06_login_signup.png` | Split-screen authentication connected to persistent SQLite sessions |

---

## 13. API Documentation

All API responses return JSON with `"success": true | false`.

### Catalog & Recommendation Endpoints (`backend/routes.py`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Application status, startup-cached model state, and catalog counts (`404` total, `395` reviewed, `9` cold-start) |
| `GET` | `/api/products` | Paginated catalog with optional filters: `page`, `per_page`, `brand`, `tertiary_category`, `skin_type` (`dry`/`oily`/`combination`/`normal`), `min_budget`, `max_budget`, `search`, `sort_by` (`review_count`, `price_asc`, `price_desc`, `rating`, `name`) |
| `GET` | `/api/products/<product_id>` | Full product details, explicit suitability flags, normalized ingredients, highlights, sentiment, and customer skin-type review statistics |
| `GET` | `/api/products/<product_id>/similar` | Top `limit` (default `5`, max `50`) content-similar moisturisers using `similarity_matrix` |
| `GET` | `/api/filters` | Dynamically extracted skin types, INR/USD min/max/median bounds, price tiers, 92 brands, top 50 ingredients, and top 25 highlights |
| `POST` | `/api/recommendations` | Generates personalised recommendations (`new` or `existing` hybrid) and records authenticated history |

#### Example `POST /api/recommendations` Request
```json
{
  "skin_type": "Dry",
  "min_budget": 1000,
  "max_budget": 4500,
  "preferred_ingredients": ["Hyaluronic Acid", "Niacinamide"],
  "avoid_ingredients": ["Fragrance"],
  "liked_products": [],
  "limit": 10
}
```

#### Example `POST /api/recommendations` Response (Abbreviated)
```json
{
  "success": true,
  "message": "Recommendations generated successfully",
  "user_type": "new",
  "skin_type": "Dry",
  "total_results": 10,
  "recommendations": [
    {
      "product_id": "P481739",
      "product_name": "Barrier+ Skin Barrier Niacinamide Restoring Gel Cream",
      "brand_name": "Skinfix",
      "price_inr": 4080.0,
      "price_usd": 48.0,
      "avg_review_rating": 4.5214,
      "recommendation_score": 0.7412
    }
  ]
}
```
*(Abbreviated live response for `limit: 10`; scores and rankings are generated dynamically from the Phase 5 model artifacts and query constraints.)*

### Authentication & User Data Endpoints (`backend/auth_routes.py`)

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/register` | Public | Creates account with hashed password (`201 Created`); rejects duplicate email (`409 Conflict`) |
| `POST` | `/api/auth/login` | Public | Verifies credentials (`200 OK` or `401 Unauthorized`); sets `HttpOnly` Flask session cookie |
| `POST` | `/api/auth/logout` | Public | Clears active session (`200 OK`) |
| `GET` | `/api/auth/me` | Public | Returns `{ "authenticated": true/false, "user": ... }` |
| `GET` / `POST` | `/api/user/saved` | Required | Lists or saves a `product_id` strictly scoped to the logged-in `user_id` |
| `DELETE` | `/api/user/saved/<product_id>` | Required | Removes a saved `product_id` for the logged-in `user_id` |
| `GET` / `PUT` | `/api/user/preferences` | Required | Retrieves or updates the authenticated user's skincare & budget preferences |
| `GET` | `/api/user/history` | Required | Lists the authenticated user's past recommendation queries |

---

## 14. Authentication & Database Details

- **Database Engine:** SQLite stored at `database/sephora_app.db` (`PRAGMA journal_mode = WAL` and `PRAGMA foreign_keys = ON`).
- **Tables Managed Automatically in `backend/database.py`:**
  - `users`: `id`, `full_name`, `email UNIQUE COLLATE NOCASE`, `password_hash`, `created_at`, `updated_at`
  - `saved_products`: `id`, `user_id` (`FK -> users(id) ON DELETE CASCADE`), `product_id`, `created_at`, `UNIQUE(user_id, product_id)`
  - `user_preferences`: `user_id` (`PK/FK`), `skin_type`, `min_budget`, `max_budget`, `preferred_ingredients_json`, `avoid_ingredients_json`, `liked_products_json`, `updated_at`
  - `recommendation_history`: `id`, `user_id` (`FK`), `skin_type`, `min_budget`, `max_budget`, `preferred_ingredients_json`, `avoid_ingredients_json`, `liked_products_json`, `top_product_ids_json`, `total_results`, `created_at`
- **Security Practices:** Passwords hashed with `werkzeug.security.generate_password_hash` (never stored in plaintext), durable signing secret via `SEPHORA_SECRET_KEY` or `database/.flask_secret`, `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = "Lax"`, and strict SQL `WHERE user_id = ?` isolation across all `/api/user/*` endpoints.

---

## 15. Future Improvements

- Recover verified product packaging photography for the remaining **33** fallback SKUs (11 full-size SKUs and 22 Mini/Travel/Jumbo/Refill editions) when official sources become accessible.
- Integrate verified Indian retail pricing (`₹`) or live FX feeds from authorised domestic storefronts to replace the fixed illustrative `1 USD = ₹85.00` conversion estimate.
- Add transactional SMTP email delivery for the `/forgot-password` recovery flow and optional account profile management.
- Incorporate online feedback loops (explicit saves and recommendation click interactions) to complement historical Sephora review training splits.
- Add automated end-to-end headless browser tests (Playwright/Selenium) in CI alongside the 30 Python `unittest` checks.

---

## 16. Author & GitHub Information

- **Author:** `Anija-S-Madhu`
- **Project:** **SEPHORA – Predict Your Next Moisturiser** (*"Care That Feels Like You."*)
- **Repository:** `https://github.com/Anija-S-Madhu/SEPHORA-PROJECT-YOUR-NEXT-MOISTURISER`
- **Role & Focus:** End-to-End Data Science, NLP/Content-Based & Hybrid Recommendation Modeling, Flask API Engineering, SQLite Persistence, and Responsive Frontend Integration.
