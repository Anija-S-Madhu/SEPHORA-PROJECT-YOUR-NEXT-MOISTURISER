# Phase 6: Flask Backend & API Implementation Report

**Project:** SEPHORA – Predict Your Next Moisturiser  
**Backend Directory:** `backend/`  
**Test Suite:** `tests/test_phase6_backend.py`  
**Scope:** Phase 6 Flask REST API & ML serving layer (no Phase 7 frontend, no Phase 8 database/auth, no model retraining).

---

## 1. Backend Architecture

The Flask backend follows an application-factory + layered-service pattern designed for clean separation of concerns and future Phase 8 database integration:

- **`backend/__init__.py`:** Package marker.
- **`backend/config.py`:** `BackendConfig` dataclass centralizing artifact/dataset file paths, supported skin types (`dry`, `oily`, `combination`, `normal`), INR conversion metadata (`USD_TO_INR_RATE = 85.0`), pagination bounds, and `from_overrides()` support for isolated testing.
- **`backend/model_loader.py`:** Startup artifact loader (`load_model_bundle`) that loads `models/content_based_model.pkl`, `models/recommendation_metadata.json`, and the Phase 3/4 processed CSVs (`moisturisers.csv`, `product_features.csv`, `product_review_features.csv`, `ingredient_vocabulary.csv`) **once at application startup**. Computes Bayesian-smoothed `review_quality` (`m = 20.0`) and `cust_skin_signals` while preserving `NaN` for all 9 cold-start products. Raises `ModelLoadError` gracefully if any file is missing or corrupted.
- **`backend/validators.py`:** Strict schema and domain validators (`validate_recommendation_payload`, `validate_positive_int_param`) raising structured `APIValidationError` responses (`400`/`404`) for malformed JSON, missing personalization inputs, invalid `skin_type`, negative or inverted budgets (`min_budget > max_budget`), invalid `limit`, and unknown `product_id`s.
- **`backend/recommendation_service.py`:** Stateless-per-request `RecommendationService` attached to `app.extensions["recommendation_service"]`. Implements catalog browsing, product detail serialization (`NaN -> None`), content similarity lookup, dynamic filter extraction, strict INR budget filtering, synonym-aware preferred/avoided ingredient matching (with missing-ingredient safety guard), and the dual New-User / Existing-User hybrid ranking workflows.
- **`backend/routes.py`:** Flask Blueprint (`api_bp`, prefix `/api`) exposing all six REST endpoints.
- **`backend/app.py`:** Flask application factory (`create_app`), CORS headers for Phase 7 frontend integration, JSON error handlers (`400`, `404`, `405`, `500`, `503`), and runnable entrypoint (`python -m backend.app`).

---

## 2. Files Created & Modified

### Files Created
- `backend/__init__.py`
- `backend/config.py`
- `backend/model_loader.py`
- `backend/validators.py`
- `backend/recommendation_service.py`
- `backend/routes.py`
- `backend/app.py`
- `tests/test_phase6_backend.py`
- `reports/phase6_backend_report.md` (this report)

### Files Modified
- `requirements.txt` (populated from empty file with verified environment versions: `Flask==3.1.3`, `pandas==3.0.5`, `numpy==2.5.1`, `scikit-learn==1.9.0`, `scipy==1.18.0`, `matplotlib==3.11.0`, `seaborn==0.13.2`).

### Unchanged Artifacts Verified
- All raw datasets (`dataset/raw/*`), Phase 3 datasets (`dataset/processed/*.csv`), Phase 4 features (`dataset/processed/features/*`), and Phase 5 trained artifacts (`models/content_based_model.pkl`, `models/recommendation_metadata.json`) remain completely unmodified.

---

## 3. API Endpoints Implemented

| Method & Path | Purpose | Status Codes |
|---|---|---|
| `GET /api/health` | Application health, model loading status, product/cold-start counts | `200` (healthy), `503` (missing/corrupted model) |
| `GET /api/products` | Paginated catalog (`page`, `per_page`, `brand`, `tertiary_category`, `skin_type`, `min_budget`, `max_budget`, `search`, `sort_by`) | `200`, `400`, `503` |
| `GET /api/products/<product_id>` | Full product details (USD & estimated INR prices, ingredients, highlights, rating/sentiment, explicit suitability, customer skin-type stats) | `200`, `404`, `503` |
| `GET /api/products/<product_id>/similar` | Top-N content-similar moisturisers from Phase 5 `similarity_matrix` (`limit` param) | `200`, `404`, `400`, `503` |
| `GET /api/filters` | Dynamic filter metadata from datasets (skin types, INR/USD ranges, price tiers, categories, 92 brands, top 50 ingredients, top 25 highlights) | `200`, `503` |
| `POST /api/recommendations` | Personalised facial moisturiser recommendations (`skin_type`, `min_budget`, `max_budget`, `preferred_ingredients`, `avoid_ingredients`, `liked_products`, `limit`) | `200`, `400`, `503` |

---

## 4. Recommendation Workflow

1. **Input Validation & Filtering:**
   - Validates JSON body, `skin_type` (`dry`, `oily`, `combination`, `normal`), INR budget bounds (`min_budget <= price_inr <= max_budget`), `preferred_ingredients`, `avoid_ingredients`, `liked_products`, and `limit` (`1..100`).
   - **Avoided Ingredients Guard:** Matches against `ingredients_normalized` using transparent cosmetic family synonyms (e.g., `fragrance` → `fragrance`/`parfum`). Any product missing ingredient data (`5` products with `ingredients_available == False`) is **excluded** when `avoid_ingredients` is non-empty so the API never falsely implies a product is free of an avoided ingredient.
2. **Dual User Routing (Reusing Phase 5 Weights Without Modification):**
   - **New Users (`liked_products` empty):** Uses Phase 5 **Skin-Aware Hybrid** (`content=0.42`, `review=0.50`, `skin_explicit=0.03`, `skin_cust=0.05`). If `preferred_ingredients` is provided, `content_score` combines exact/synonym ingredient match ratio (`60%`) and cosine similarity from `ingredient_tfidf_vectorizer` (`40%`).
   - **Existing Users (`liked_products` non-empty):** Uses Phase 5 **Validation-Tuned Hybrid** (`content=0.45`, `review=0.55`, `skin_explicit=0.0`, `skin_cust=0.0`), computing `content_score` as mean cosine similarity to liked products via `similarity_matrix` and excluding `liked_products` from results. When `preferred_ingredients` is also supplied, it blends `0.80 * base_hybrid + 0.20 * preferred_ingredient_score`.
3. **Cold-Start Product Preservation:**
   - All **404** products (including the **9** zero-review products) remain eligible. Cold-start items preserve `rating = null`, `review_quality_score = null`, and `is_cold_start = true`, and hybrid scoring renormalizes over non-missing product metadata (`content` + `explicit_skin_suitability`).

---

## 5. Testing Methodology & Actual Results

### Automated Unit & API Test Suite (`tests/test_phase6_backend.py`)
Executed via `python -m unittest discover -s tests -v`:
- **Total tests:** **15 test methods** (covering all 22 Phase 6 verification checks)
- **Result:** **15 / 15 PASSED (`OK`) in 0.753s**
- **Verified Behaviors:**
  - Single startup model load (verified via `patch("backend.model_loader.load_model_bundle")` confirming zero reloads during requests).
  - `/api/health` (`200`, `404` total, `9` cold-start), `/api/products` pagination & price sorting, `/api/products/<id>` for both reviewed (`P248407`) and cold-start (`P503998` returning `rating: None`), `/api/products/P441101/similar` (returning cold-start `P481168`), and `/api/filters`.
  - Distinct recommendations across all 4 skin types (`Dry`, `Oily`, `Combination`, `Normal`).
  - Strict INR budget filtering (`1000–3500`), preferred ingredient matching (`Hyaluronic Acid`, `Niacinamide`), avoided ingredient exclusion (`Fragrance`, confirming missing-ingredient products are also excluded), new vs. existing workflows, cold-start eligibility without fabricated ratings, empty-result handling (`min_budget=1, max_budget=10` → `200`, `total_results=0`), error handling (`400`/`404` on invalid/missing inputs and unknown IDs), missing/corrupted model artifact resilience (`503`), and strict JSON compliance (no `NaN` tokens).

### Live HTTP Server End-to-End Probe
Started the Flask server (`werkzeug.serving.make_server` on `127.0.0.1:5055`) and probed all 6 live HTTP endpoints in one session:
- `GET /api/health` → `200 OK` (`healthy`, `model_loaded=True`, `total_products=404`)
- `GET /api/products?page=1&per_page=3` → `200 OK` (`404` total, `3` returned)
- `GET /api/products/P248407` → `200 OK` (`Ultra Repair Cream Intense Hydration`, `price_inr=3230.0`)
- `GET /api/products/P248407/similar?limit=3` → `200 OK` (top match `P375534`, `similarity_score=0.6033`)
- `GET /api/filters` → `200 OK` (`4` skin types, `92` brands)
- `POST /api/recommendations` (`Dry`, `500–4000 INR`, `Hyaluronic Acid` + `Niacinamide`, avoid `Fragrance`) → `200 OK` (`new`, `skin_aware_hybrid`, `10` results, top product `P502046`, `score=0.7211`)

---

## 6. Known Limitations

1. **Estimated INR Pricing:** `price_inr` is converted from Sephora USD prices at a fixed `85.0` rate, not live Indian retail pricing.
2. **Product Prose Descriptions:** Raw Sephora `product_info.csv` has `variation_desc` missing for all 404 moisturisers; `/api/products/<id>` returns `description: null` alongside `highlights_summary` and `highlights` rather than inventing marketing copy.
3. **Production Review Inference Context:** Runtime `review_quality` and `cust_skin_signals` are derived from `dataset/processed/features/product_review_features.csv` (fast 101 KB startup without re-reading 177 MB of raw reviews). Offline Phase 5 evaluation still relies on `train_reviews` only.
4. **No Persistence / Auth Yet:** `liked_products` is supplied per request; persistent user profiles, saved routines, and authentication are deferred to Phase 8.
5. **Development WSGI Server:** `backend/app.py` runs Flask's built-in development server for local development/testing; production deployment would use a WSGI server (e.g., Gunicorn/Waitress).

---

## 7. Phase 7 Readiness

The backend is ready for **Phase 7 (Frontend Development)**:
- All 6 REST endpoints are live, validated, JSON-clean, and CORS-enabled (`Access-Control-Allow-Origin: *`).
- `/api/filters` dynamically populates frontend dropdowns/sliders (`skin_types`, `budget_inr`, `brands`, `top_ingredients`, `top_highlights`).
- `/api/products`, `/api/products/<id>`, `/api/products/<id>/similar`, and `/api/recommendations` provide complete payloads for catalog browsing, product detail views, similar-item carousels, and interactive preference forms.
