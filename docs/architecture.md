# System Architecture — SEPHORA – Predict Your Next Moisturiser

> **Care That Feels Like You.**

This document details the complete end-to-end architecture of **SEPHORA – Predict Your Next Moisturiser**, an AI/ML-powered personalised facial moisturiser recommendation web application built with a multi-block hybrid recommender, a Flask REST backend, SQLite per-user persistence, and a responsive single-page frontend backed by verified local product photography.

![SEPHORA — Predict Your Next Moisturiser System Architecture](architecture.png)

---

## 1. Architectural Principles

- **Offline Training vs. Online Serving Separation:** Feature extraction (`Phase 4`) and hybrid ML model construction/evaluation (`Phase 5`) execute offline and freeze verified artifacts into `models/` and `dataset/processed/`. The runtime Flask server (`backend/app.py`) loads these artifacts **once at startup** and never retrains or mutates raw/processed datasets.
- **Anti-Leakage Design:** Held-out validation (`val_reviews`) and test (`test_reviews`) splits are excluded from feature computation. Product review signals used by the model (`bayesian_m = 20.0`, recommendation percentage, lexicon sentiment, and customer skin-type signals) are derived strictly from training history via `compute_product_review_features()`.
- **Cold-Start Preservation:** All **404** facial moisturisers—including the **9** products with zero reviews (`has_reviews == 0`)—remain eligible across API filtering, similarity search, and hybrid scoring via weight renormalization over available content/metadata signals without fabricating ratings.
- **Strict Per-User Isolation & Explicit Boundaries:** Authenticated user saves, preferences, and query histories live in SQLite (`database/sephora_app.db`) scoped strictly by `WHERE user_id = ?`. INR (`₹`) pricing uses a fixed illustrative rate (`usd_to_inr_rate = 85.0`, i.e., `1 USD = ₹85.00`), not a live exchange rate or verified Indian retail price.

---

## 2. End-to-End Flow (Mermaid)

```mermaid
flowchart TD
    Raw["Sephora Raw Dataset (dataset/raw/: 8,494 SKUs, 1,094,411 reviews)"]
    Prep["Phase 3 Preprocessing (404 Moisturisers, 214,942 Cleaned Reviews, INR Estimate)"]
    Feat["Phase 4 Feature Engineering (product_features.csv 404x102, 2,574 INCI Tokens)"]
    ML["Phase 5 Hybrid Model (5-Block TF-IDF Cosine Sim + Bayesian Review Signals)"]
    Bundle["Frozen Artifacts (models/content_based_model.pkl, recommendation_metadata.json, processed/*.csv)"]

    Loader["Startup Model Loader (backend/model_loader.py - Loaded 1x in create_app)"]
    Flask["Flask App & REST API (backend/app.py, routes.py, validators.py)"]
    RecSvc["RecommendationService (backend/recommendation_service.py)"]
    Auth["Auth & Isolation Layer (backend/auth_routes.py)"]
    DB["SQLite DB - WAL Mode (backend/database.py -> database/sephora_app.db)"]

    SPA["Responsive Frontend SPA (frontend/index.html, css/styles.css, js/*.js)"]
    Images["Verified Image Assets (371/404 SKUs, 485 SHA-256 Files + 33 Fallbacks)"]
    User["User Journey (#/quiz -> #/results, #/discover, #/product, #/compare, #/saved)"]

    Raw --> Prep --> Feat --> ML --> Bundle
    Bundle -->|"Load 1x at startup"| Loader
    Loader --> RecSvc
    Flask -->|"Validate & score"| RecSvc
    Flask -->|"Log auth prefs & history"| DB
    Auth <-->|"WHERE user_id = ?"| DB
    SPA <-->|"JSON REST (/api/*)"| Flask
    SPA <-->|"HttpOnly Session Cookies (/api/auth/*, /api/user/*)"| Auth
    Flask -.->|"Static file serving"| Images
    Images -->|"productImages.js"| SPA
    User -->|"Quiz, filters & auth actions"| SPA
    SPA -->|"Match cards, galleries & comparison"| User
```

---

## 3. Layer-by-Layer Component Architecture

### 3.1 Offline Data, Preprocessing & Feature Engineering (`Phases 1–4`)

| Component | Source Location | Scope & Responsibilities |
|---|---|---|
| **Sephora Raw Dataset** | `dataset/raw/` | Read-only unmodified CSV sources: `product_info.csv` (`8,494` products) and 5 review shards (`1,094,411` total reviews). |
| **Data Cleaning & Preprocessing** | `dataset/processed/` | Scoped strictly to facial moisturisers (`primary_category = Skincare`, `secondary_category = Moisturizers`, `tertiary_category` in `Moisturizers` [386] + `Night Creams` [17] + `P505209` [1] = **404 products**). Removed `97` duplicates leaving **214,942 cleaned reviews** across **156,354 unique authors**, preserved `NaN` values, normalised INCI names (`ingredients_normalized`), and added illustrative `price_inr` (`1 USD = ₹85.00`). |
| **Feature Engineering** | `notebooks/phase4_feature_engineering.py`, `dataset/processed/features/` | Produces leak-free `product_features.csv` (`404 × 102`: price tiers, `size_ml_approx`, top-25 ingredient flags, 10 active ingredient families, 26 `hl_*` highlight tags, `explicit_suitable_{dry,oily,combination,normal}` extracted from `"Best for ... Skin"` badges on `185` products with `219` kept `<NA>`, and `content_text`), `ingredient_vocabulary.csv` (`2,574 × 7` INCI tokens), and `compute_product_review_features()`. |

### 3.2 Hybrid ML Recommendation Engine & Frozen Artifacts (`Phase 5`)

Implemented in `notebooks/phase5_recommendation_model.py` and evaluated in `notebooks/phase5_evaluation.py`:

- **Multi-Block Content Model (`404 × 7,585` L2-normalized sparse matrix in `models/content_based_model.pkl`):**
  1. `content_tfidf` (`weight = 1.0`) — 1–2 gram TF-IDF over brand, name, category, highlights, and ingredients.
  2. `ingredient_tfidf` (`weight = 1.2`) — unigram TF-IDF over atomic normalized INCI tokens.
  3. `highlights_suitability` (`weight = 0.9`) — `26` `hl_*` highlight flags, `is_night_cream`, and `4` explicit skin suitability flags.
  4. `actives_ingredients` (`weight = 0.8`) — top-25 frequent ingredient flags + `10` active family indicators.
  5. `price` (`weight = 0.35`) — min-max scaled USD price and `log_price_usd`.
- **Training-Split Review Quality Signal (`train_reviews = 172,113` rows across `394` reviewed products; `10` train-split cold-start SKUs kept as `NaN`):**
  - Bayesian-smoothed rating (`m = 20.0`, train mean `4.3264`) — `45%`
  - Normalized log review count — `25%`
  - Non-null recommendation percentage (`train mean = 85.05%`) — `15%`
  - Deterministic lexicon review sentiment — `15%`
- **Dual Hybrid Weight Configurations (`models/recommendation_metadata.json`):**
  - **Existing-User (`tuned_hybrid_weights`):** `content = 0.45`, `review = 0.55`, `skin_explicit = 0.0`, `skin_cust = 0.0` (`NDCG@10 = 0.28037`, `Recall@10 = 0.33950`, `Coverage@10 = 70.54%` across **23,962** verified held-out test queries).
  - **New-User (`Skin-Aware Reference`):** `content = 0.42`, `review = 0.50`, `skin_explicit = 0.03`, `skin_cust = 0.05`.

### 3.3 Flask Backend & Recommendation Service (`Phase 6`)

The Flask application runs on `127.0.0.1:5000` (`backend/app.py` -> `create_app()`), serving both the JSON REST APIs and the static SPA bundle (`frontend/`):

- **Startup Cache (`backend/model_loader.py`):** Loads `models/content_based_model.pkl`, `models/recommendation_metadata.json`, and processed feature CSVs **once at startup**, computing `ModelBundle` (`review_quality`, `bayes_rating`, and per-skin `cust_skin_signals`). Returns HTTP `503` if required artifacts are missing or corrupted.
- **Validation (`backend/validators.py`):** Validates JSON payloads, numeric pagination (`page`, `per_page`), supported skin types (`dry`, `oily`, `combination`, `normal`), budget range bounds (`min_budget <= max_budget`), and valid `product_id`s.
- **Inference (`backend/recommendation_service.py`):**
  - Routes `new` users (`liked_products == []`) to the Skin-Aware Hybrid scorer and `existing` users (`liked_products != []`) to the Validation-Tuned Liked-Seed centroid scorer (`seed_weight` weighting).
  - Applies **hard INR (`₹`) budget filtering** (`min_budget <= price_inr <= max_budget`).
  - Applies **avoided-ingredient exclusion** using `INGREDIENT_SYNONYMS` + literal token checks, conservatively excluding products with missing ingredient lists (`5` SKUs) whenever `avoid_ingredients` is non-empty.
  - Boosts rankings by **preferred-ingredient relevance** (`60%` exact/synonym hit ratio + `40%` `ingredient_tfidf_vectorizer` cosine similarity).
- **Catalog & ML Routes (`backend/routes.py`):**
  - `GET /api/health` — startup status, model state, and catalog counts (`404` total / `395` reviewed / `9` cold-start).
  - `GET /api/filters` — dynamically computed skin types, INR/USD bounds, price tiers, `92` brands, top `50` ingredients, and top `25` highlights.
  - `GET /api/products` & `GET /api/products/<product_id>` & `GET /api/products/<product_id>/similar` — filtered paginated catalog, product monograph details, and `similarity_matrix` content neighbors.
  - `POST /api/recommendations` — validates inputs, invokes `RecommendationService.recommend()`, and (when a valid `session["user_id"]` is present) saves user preferences and query history to SQLite.

### 3.4 SQLite Database & Authentication Isolation (`Phase 8`)

Managed by `DatabaseManager` (`backend/database.py`) using `database/sephora_app.db` with `PRAGMA journal_mode = WAL` and `PRAGMA foreign_keys = ON`:

- **Session Security:** Uses durable `SEPHORA_SECRET_KEY` (or persisted `database/.flask_secret`), `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = "Lax"`, and salted Werkzeug password hashes (`generate_password_hash` / `check_password_hash`).
- **Schema (`4` tables):**
  - `users` (`id`, `full_name`, `email UNIQUE COLLATE NOCASE`, `password_hash`, `created_at`, `updated_at`)
  - `saved_products` (`id`, `user_id` FK -> `users(id) ON DELETE CASCADE`, `product_id`, `created_at`, `UNIQUE(user_id, product_id)`)
  - `user_preferences` (`user_id` PK/FK, `skin_type`, `min_budget`, `max_budget`, `preferred_ingredients_json`, `avoid_ingredients_json`, `liked_products_json`, `updated_at`)
  - `recommendation_history` (`id`, `user_id` FK, query filters, `top_product_ids_json`, `total_results`, `created_at`)
- **Auth & Isolated Routes (`backend/auth_routes.py`):** `/api/auth/{register,login,logout,me}` handle account creation (`409` on duplicate email) and session state, while `/api/user/{saved,preferences,history}` require an active session (`401` otherwise) and restrict all SQL reads/writes to `WHERE user_id = ?`.

### 3.5 Responsive Frontend SPA, Verified Image Assets & User Journey (`Phases 7 & 9`)

- **Presentation Layer (`frontend/`):** Vanilla ES6 modules (`api.js` using `credentials: "include"`, `main.js` hash router, `state.js` session state sync, `components.js` reusable cards/galleries) styled in `css/styles.css` with the fixed 6-colour palette (`#F8F4EF`, `#E8C8C5`, `#D8C3A5`, `#C99596`, `#FFFEFC`, `#493A36`) and reduced-motion accessibility support.
- **Verified Product Imagery (`Phase 9`):** `frontend/assets/images/product_image_manifest.json` and `frontend/js/productImages.js` map **371 / 404 (91.8%)** products to **485** locally hosted, SHA-256 deduplicated product photographs (**114** dual-image detail galleries + **257** single-image products), while **33** unmatched/variant SKUs retain a clean neutral monogram fallback.
- **Interactive User Journey:** Visitors explore catalog items (`#/discover`), build a profile in the 5-step wizard (`#/quiz`), inspect ranked moisturisers (`#/results`) with scores and INR prices, view multi-photo details and similar items (`#/product/<id>`), compare up to 4 products (`#/compare`), and—when authenticated via `#/login` or `#/signup`—persist saved favourites (`#/saved`), preferences, and recommendation history across server restarts.

---

## 4. Runtime Execution Sequence

1. **Server Startup:** `create_app()` initializes SQLite tables (`DatabaseManager`), loads the durable Flask secret key, calls `load_model_bundle()` once to build RAM-cached ML arrays and TF-IDF matrices, and registers `api_bp`, `auth_bp`, and `user_bp`.
2. **Client Hydration:** Loading `http://127.0.0.1:5000/` serves `frontend/index.html`; `main.js` checks `GET /api/auth/me` (and hydrates `/api/user/saved` + `/api/user/preferences` if signed in) and loads dynamic options from `GET /api/filters`.
3. **Personalised Inference:** Submitting the 5-step quiz sends `POST /api/recommendations`; Flask validates constraints, filters INR budget and avoided ingredients, scores all eligible candidates via either the **New-User Skin-Aware** or **Existing-User Tuned Hybrid** pathway, optionally writes authenticated query history to SQLite, and returns ranked JSON enriched by `productImages.js` on the client.
