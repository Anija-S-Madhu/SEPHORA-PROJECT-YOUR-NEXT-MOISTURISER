"""Phase 8 Automated Tests: SQLite Persistence, Auth, Security, Isolation, and Frontend Wiring."""

import os
import sqlite3
import tempfile
import unittest

from werkzeug.security import check_password_hash

from backend.app import create_app
from backend.config import BASE_DIR


class Phase8AuthAndDatabaseTestCase(unittest.TestCase):
    """Comprehensive verification for SQLite user accounts, sessions, and per-user isolation."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_sephora.db")
        self.app = create_app({"database_path": self.db_path, "secret_key": None})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _register(self, client, full_name, email, password, confirm=None):
        return client.post(
            "/api/auth/register",
            json={
                "full_name": full_name,
                "email": email,
                "password": password,
                "confirm_password": confirm if confirm is not None else password,
                "terms_accepted": True,
            },
        )

    def test_01_register_hashes_password_and_prevents_duplicates(self):
        resp = self._register(self.client, "Alice Tester", "Alice@Example.com", "StrongPass123")
        self.assertEqual(resp.status_code, 201)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["user"]["email"], "alice@example.com")
        self.assertNotIn("password_hash", data["user"])

        # Verify SQLite row stores salted hash, never plaintext
        conn = sqlite3.connect(self.db_path)
        row = conn.execute("SELECT email, password_hash FROM users WHERE email = ?", ("alice@example.com",)).fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertNotEqual(row[1], "StrongPass123")
        self.assertTrue(check_password_hash(row[1], "StrongPass123"))

        # Duplicate email (different casing) must be rejected with 409
        dup = self._register(self.client, "Alice Clone", "alice@example.com", "AnotherPass123")
        self.assertEqual(dup.status_code, 409)
        self.assertFalse(dup.get_json()["success"])

    def test_02_login_logout_and_invalid_credentials(self):
        self._register(self.client, "Bob Tester", "bob@example.com", "MySecretPass9")
        self.client.post("/api/auth/logout")

        me_out = self.client.get("/api/auth/me").get_json()
        self.assertFalse(me_out["authenticated"])
        self.assertIsNone(me_out["user"])

        # Wrong password -> 401
        bad_pw = self.client.post("/api/auth/login", json={"email": "bob@example.com", "password": "WrongPassword"})
        self.assertEqual(bad_pw.status_code, 401)

        # Unknown email -> 401
        bad_email = self.client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "MySecretPass9"})
        self.assertEqual(bad_email.status_code, 401)

        # Valid login -> 200 & active session
        ok_login = self.client.post("/api/auth/login", json={"email": "bob@example.com", "password": "MySecretPass9", "remember_me": True})
        self.assertEqual(ok_login.status_code, 200)
        self.assertEqual(ok_login.get_json()["user"]["email"], "bob@example.com")

        me_in = self.client.get("/api/auth/me").get_json()
        self.assertTrue(me_in["authenticated"])
        self.assertEqual(me_in["user"]["email"], "bob@example.com")

        # Logout clears session
        out = self.client.post("/api/auth/logout")
        self.assertEqual(out.status_code, 200)
        self.assertFalse(self.client.get("/api/auth/me").get_json()["authenticated"])

    def test_03_strict_per_user_data_isolation_and_unauth_guards(self):
        # Unauthenticated requests to protected endpoints -> 401
        self.assertEqual(self.client.get("/api/user/saved").status_code, 401)
        self.assertEqual(self.client.get("/api/user/preferences").status_code, 401)
        self.assertEqual(self.client.get("/api/user/history").status_code, 401)

        # User A session
        client_a = self.app.test_client()
        self._register(client_a, "User Alpha", "alpha@example.com", "PasswordAlpha1")
        self.assertEqual(client_a.post("/api/user/saved", json={"product_id": "P248407"}).status_code, 201)
        self.assertEqual(
            client_a.post(
                "/api/recommendations",
                json={"skin_type": "Dry", "min_budget": 1000, "max_budget": 4000},
            ).status_code,
            200,
        )

        # User B session
        client_b = self.app.test_client()
        self._register(client_b, "User Beta", "beta@example.com", "PasswordBeta2")
        b_saved = client_b.get("/api/user/saved").get_json()
        b_prefs = client_b.get("/api/user/preferences").get_json()
        b_hist = client_b.get("/api/user/history").get_json()

        self.assertEqual(b_saved["saved_product_ids"], [])
        self.assertIsNone(b_prefs["preferences"])
        self.assertEqual(b_hist["history"], [])

        # User B cannot delete User A's saved product
        del_attempt = client_b.delete("/api/user/saved/P248407").get_json()
        self.assertFalse(del_attempt["removed"])

        # User A still has her own saved product, preferences, and history
        a_saved = client_a.get("/api/user/saved").get_json()
        a_prefs = client_a.get("/api/user/preferences").get_json()
        a_hist = client_a.get("/api/user/history").get_json()
        self.assertEqual(a_saved["saved_product_ids"], ["P248407"])
        self.assertEqual(a_prefs["preferences"]["skin_type"], "dry")
        self.assertEqual(a_hist["total_items"], 1)

    def test_04_accounts_and_data_persist_after_server_restart(self):
        # Instance 1: create account and save data
        self._register(self.client, "Persistent User", "persist@example.com", "PersistPass99")
        self.client.post("/api/user/saved", json={"product_id": "P394639"})
        self.client.put(
            "/api/user/preferences",
            json={"skin_type": "Oily", "min_budget": 500, "max_budget": 3000, "preferred_ingredients": ["Niacinamide"]},
        )
        cookies = self.client.get_cookie_jar() if hasattr(self.client, "get_cookie_jar") else None
        del cookies

        # Instance 2: simulate full Flask server restart pointing to same SQLite DB
        restarted_app = create_app({"database_path": self.db_path, "secret_key": None})
        restarted_client = restarted_app.test_client()

        login_resp = restarted_client.post(
            "/api/auth/login",
            json={"email": "persist@example.com", "password": "PersistPass99"},
        )
        self.assertEqual(login_resp.status_code, 200)
        self.assertEqual(login_resp.get_json()["user"]["full_name"], "Persistent User")

        saved_after = restarted_client.get("/api/user/saved").get_json()
        prefs_after = restarted_client.get("/api/user/preferences").get_json()
        self.assertEqual(saved_after["saved_product_ids"], ["P394639"])
        self.assertEqual(prefs_after["preferences"]["skin_type"], "oily")
        self.assertEqual(prefs_after["preferences"]["preferred_ingredients"], ["Niacinamide"])

    def test_05_validation_errors_and_phase7_preview_notice_removed(self):
        # Invalid registration inputs
        bad_reg = self._register(self.client, "A", "not-an-email", "short", "mismatch")
        self.assertEqual(bad_reg.status_code, 400)

        # Verify Phase 7 preview banners are removed from frontend/js/pages/auth.js
        with open(os.path.join(BASE_DIR, "frontend", "js", "pages", "auth.js"), "r", encoding="utf-8") as f:
            auth_js = f.read()
        self.assertNotIn("Phase 7 Preview", auth_js)
        self.assertNotIn("Phase 8", auth_js)
        self.assertIn("api.login", auth_js)
        self.assertIn("api.register", auth_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
