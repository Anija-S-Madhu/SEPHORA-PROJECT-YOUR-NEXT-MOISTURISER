# Phase 8: Persistent Account Storage & Authentication Report

**Project:** SEPHORA — *"Care That Feels Like You."*  
**Database File:** `database/sephora_app.db` (SQLite, WAL mode, foreign keys enforced)  
**Test Suite:** `tests/test_phase8_auth_db.py`  
**Scope:** Phase 8 persistent user accounts, secure password hashing, session management, strict per-user data isolation, and frontend integration (no ML retraining, no dataset modifications, no fake users).

---

## 1. Database & Backend Architecture

- **`backend/database.py` (`DatabaseManager`):**
  - Thread-safe SQLite manager with deterministic connection cleanup (`_connection()` context manager) and `PRAGMA foreign_keys = ON` + `PRAGMA journal_mode = WAL`.
  - **Tables created automatically on startup (`init_schema`):**
    1. `users` (`id`, `full_name`, `email UNIQUE COLLATE NOCASE`, `password_hash`, `created_at`, `updated_at`)
    2. `saved_products` (`id`, `user_id` FK → `users(id)` ON DELETE CASCADE, `product_id`, `created_at`, `UNIQUE(user_id, product_id)`)
    3. `user_preferences` (`user_id` PK/FK → `users(id)` ON DELETE CASCADE, `skin_type`, `min_budget`, `max_budget`, `preferred_ingredients_json`, `avoid_ingredients_json`, `liked_products_json`, `updated_at`)
    4. `recommendation_history` (`id`, `user_id` FK → `users(id)` ON DELETE CASCADE, `skin_type`, `min_budget`, `max_budget`, `preferred_ingredients_json`, `avoid_ingredients_json`, `liked_products_json`, `top_product_ids_json`, `total_results`, `created_at`)
  - **Durable Secret Key (`get_or_create_secret_key`):** Reads `SEPHORA_SECRET_KEY` env var or persists a 256-bit hex secret in `database/.flask_secret` so signed sessions remain valid across Flask server restarts.

- **`backend/auth_routes.py` (`auth_bp` & `user_bp`):**
  - `POST /api/auth/register` — Validates full name, email format, password length (≥ 8), matching `confirm_password`, and terms acceptance; normalizes email lowercase; rejects duplicate emails (`409 Conflict`); hashes passwords via `werkzeug.security.generate_password_hash`; creates active Flask session (`201 Created`).
  - `POST /api/auth/login` — Verifies credentials via `werkzeug.security.check_password_hash`; returns uniform `401 Unauthorized` (`"Invalid email or password."`) on failure; supports `remember_me` permanent session (`200 OK`).
  - `POST /api/auth/logout` — Clears active Flask session (`200 OK`).
  - `GET /api/auth/me` — Returns current authenticated user profile or `authenticated: false` (`200 OK`).
  - `GET /api/user/saved`, `POST /api/user/saved`, `DELETE /api/user/saved/<product_id>` — Strictly authenticated (`401` if guest) and scoped by `WHERE user_id = ?`.
  - `GET /api/user/preferences`, `PUT /api/user/preferences`, `GET /api/user/history` — Strictly authenticated (`401` if guest) and scoped by `WHERE user_id = ?`.

- **`backend/routes.py` & `backend/app.py`:**
  - `POST /api/recommendations` preserves exact Phase 5 recommendation scoring and optionally records preferences and query history when an authenticated user session is active.
  - Configured `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = "Lax"`, `PERMANENT_SESSION_LIFETIME = 14 days`, and credential-enabled CORS headers (`Access-Control-Allow-Credentials: true`).

---

## 2. Frontend Integration

- **`frontend/js/api.js`:** Enabled `credentials: "include"` on all API calls and added `register`, `login`, `logout`, `getCurrentUser`, `getSavedProducts`, `saveProduct`, `unsaveProduct`, `getUserPreferences`, and `saveUserPreferences`.
- **`frontend/js/state.js`:** Added `hydrateSession()`, `applyAuthenticatedUser()`, `logoutUser()`, and database-backed `toggleSaveProduct()` (syncing `savedIds` and `preferences` per account, and clearing all private state on logout).
- **`frontend/js/pages/auth.js`:** Removed both Phase 7 preview notice banners from Login and Sign Up, wired forms to `POST /api/auth/login` and `POST /api/auth/register`, and added clear loading/success/error states without altering layout or typography.
- **`frontend/index.html`, `frontend/css/styles.css`, `frontend/js/main.js`, `frontend/js/pages/results.js`:** Added session-aware navbar controls (`Hi, <FirstName>`, `Saved (N)` linking to `#/saved`, and `Logout` button on desktop and mobile drawer).

---

## 3. Automated Test Results

Executed `python -m unittest discover -s tests -v`:
- **Total:** **25 / 25 tests passed (`OK`) in 3.778s** across Phase 6 (`15`), Phase 7 (`5`), and Phase 8 (`5`):
  - `test_01_register_hashes_password_and_prevents_duplicates` — verifies salted hash in SQLite (never plaintext) and case-insensitive `409 Conflict` duplicate rejection.
  - `test_02_login_logout_and_invalid_credentials` — verifies `401` on invalid credentials, `200` on valid login, `/api/auth/me`, and session clearing on logout.
  - `test_03_strict_per_user_data_isolation_and_unauth_guards` — verifies `401` for unauthenticated `/api/user/*` calls and confirms User B cannot read or delete User A's saved products, preferences, or history.
  - `test_04_accounts_and_data_persist_after_server_restart` — simulates full Flask server restart against the same SQLite DB file and confirms user login, saved products, and preferences persist intact.
  - `test_05_validation_errors_and_phase7_preview_notice_removed` — verifies invalid input handling and confirms all Phase 7 preview banners were removed from `frontend/js/pages/auth.js`.

---

## 4. Verification Summary & Scope Compliance

- **Phase 1–7 Preserved:** Raw datasets, processed CSVs, Phase 4 feature files, and Phase 5 trained models (`content_based_model.pkl`, `recommendation_metadata.json`) remain untouched.
- **Zero Fake Users:** `database/sephora_app.db` contains no seeded sample or fake user accounts; all tests run against isolated temporary SQLite databases.
- **No Phase 9 Started:** Stopped cleanly after Phase 8 verification.
