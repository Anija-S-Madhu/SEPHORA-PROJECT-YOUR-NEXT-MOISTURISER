"""Comprehensive Phase 6 test suite for the Flask backend and recommendation API."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from backend.app import create_app
from backend.config import BASE_DIR


class Phase6BackendTestCase(unittest.TestCase):
    """Covers all 22 Phase 6 verification areas against actual Phase 3-5 artifacts."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()
        cls.moist_df = pd.read_csv(
            os.path.join(BASE_DIR, "dataset", "processed", "moisturisers.csv"),
            dtype={"product_id": "string"},
            low_memory=False,
        )
        cls.valid_pids = set(cls.moist_df["product_id"].astype(str).tolist())
        cls.cold_start_pids = set(
            cls.moist_df.loc[cls.moist_df["has_reviews"] == 0, "product_id"].astype(str).tolist()
        )

    # 1. Flask application initialization & 2. Model loading
    def test_01_app_initialization_and_single_model_load(self):
        self.assertIsNotNone(self.app)
        self.assertIn("recommendation_service", self.app.extensions)
        service = self.app.extensions["recommendation_service"]
        self.assertIsNotNone(service)
        self.assertEqual(service.n_items, 404)

        # Verify model loader is NOT called on subsequent API requests
        with patch("backend.model_loader.load_model_bundle") as mock_loader:
            resp = self.client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            mock_loader.assert_not_called()

    # 3. Health-check endpoint
    def test_02_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["api_available"])
        self.assertEqual(data["total_products"], 404)
        self.assertEqual(data["cold_start_products"], 9)

    # 4. Product listing & pagination
    def test_03_products_listing_pagination_and_filtering(self):
        resp = self.client.get("/api/products?page=1&per_page=15")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["total_items"], 404)
        self.assertEqual(len(data["products"]), 15)
        for p in data["products"]:
            self.assertIn(p["product_id"], self.valid_pids)

        # Budget-bounded listing
        resp2 = self.client.get("/api/products?min_budget=1000&max_budget=2500&sort_by=price_asc")
        self.assertEqual(resp2.status_code, 200)
        d2 = resp2.get_json()
        self.assertGreater(d2["total_items"], 0)
        prices = [p["price_inr"] for p in d2["products"]]
        self.assertTrue(all(1000 <= pr <= 2500 for pr in prices))
        self.assertEqual(prices, sorted(prices))

    # 5. Individual product details
    def test_04_product_details_reviewed_and_cold_start(self):
        resp = self.client.get("/api/products/P248407")
        self.assertEqual(resp.status_code, 200)
        prod = resp.get_json()["product"]
        self.assertEqual(prod["product_id"], "P248407")
        self.assertEqual(prod["brand_name"], "First Aid Beauty")
        self.assertTrue(prod["has_reviews"])
        self.assertIsInstance(prod["ingredients"], list)
        self.assertGreater(len(prod["ingredients"]), 0)
        self.assertIn("customer_skin_type_stats", prod)
        self.assertIn("explicit_skin_suitability", prod)

        # Cold-start product must preserve None ratings (never fabricated 0)
        resp_cs = self.client.get("/api/products/P503998")
        self.assertEqual(resp_cs.status_code, 200)
        cs_prod = resp_cs.get_json()["product"]
        self.assertEqual(cs_prod["product_id"], "P503998")
        self.assertFalse(cs_prod["has_reviews"])
        self.assertEqual(cs_prod["review_count"], 0)
        self.assertIsNone(cs_prod["rating"])
        self.assertIsNone(cs_prod["avg_review_rating"])

    # 6. Similar products & Available filters
    def test_05_similar_products_and_filters_endpoints(self):
        resp = self.client.get("/api/products/P441101/similar?limit=5")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["total_results"], 5)
        sim_pids = [item["product_id"] for item in data["similar_products"]]
        self.assertNotIn("P441101", sim_pids)
        # Mini Dewy Skin Cream (P481168) is a known close formulation match
        self.assertIn("P481168", sim_pids)

        resp_f = self.client.get("/api/filters")
        self.assertEqual(resp_f.status_code, 200)
        fdata = resp_f.get_json()
        self.assertTrue(fdata["success"])
        self.assertEqual(fdata["total_products"], 404)
        self.assertEqual(fdata["skin_types"], ["Dry", "Oily", "Combination", "Normal"])
        self.assertGreater(len(fdata["brands"]), 50)
        self.assertGreater(len(fdata["top_ingredients"]), 10)

    # 7-10. Skin-type recommendations (Dry, Oily, Combination, Normal)
    def test_06_all_four_skin_types_recommendations(self):
        rec_sets = {}
        for st in ["Dry", "Oily", "Combination", "Normal"]:
            resp = self.client.post(
                "/api/recommendations",
                json={"skin_type": st, "limit": 10},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertTrue(data["success"])
            self.assertEqual(data["user_type"], "new")
            self.assertEqual(data["model_strategy"], "skin_aware_hybrid")
            self.assertEqual(data["skin_type"], st)
            self.assertEqual(data["total_results"], 10)
            rec_sets[st] = [r["product_id"] for r in data["recommendations"]]
            for r in data["recommendations"]:
                self.assertIn(r["product_id"], self.valid_pids)
                self.assertGreater(r["recommendation_score"], 0.0)
                self.assertLessEqual(r["recommendation_score"], 1.0)
        # Skin-aware hybrid must differentiate between Dry and Oily
        self.assertNotEqual(rec_sets["Dry"], rec_sets["Oily"])

    # 11. Minimum and maximum budget filtering
    def test_07_budget_filtering_strict(self):
        resp = self.client.post(
            "/api/recommendations",
            json={"skin_type": "Combination", "min_budget": 1000, "max_budget": 3500, "limit": 20},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["total_results"], 0)
        for item in data["recommendations"]:
            self.assertGreaterEqual(item["price_inr"], 1000.0)
            self.assertLessEqual(item["price_inr"], 3500.0)

    # 12. Preferred ingredient handling
    def test_08_preferred_ingredients_boost_and_match(self):
        resp = self.client.post(
            "/api/recommendations",
            json={
                "skin_type": "Dry",
                "preferred_ingredients": ["Hyaluronic Acid", "Niacinamide"],
                "limit": 10,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["total_results"], 0)
        top_matches = data["recommendations"][0]["matched_preferred_ingredients"]
        self.assertGreaterEqual(len(top_matches), 1)
        # Top recommendations should have positive content_score from ingredient match
        self.assertGreater(data["recommendations"][0]["content_score"], 0.0)

    # 13. Avoided ingredient exclusion (including missing-ingredient safety)
    def test_09_avoid_ingredients_exclusion_and_missing_ingredient_guard(self):
        resp = self.client.post(
            "/api/recommendations",
            json={
                "skin_type": "Normal",
                "avoid_ingredients": ["Fragrance"],
                "limit": 100,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["total_results"], 0)
        # Products missing ingredient data must NOT be returned as "fragrance-free"
        for item in data["recommendations"]:
            self.assertTrue(item["ingredients_available"])
            joined = " ".join(item["ingredients"]).lower()
            self.assertNotIn("fragrance", joined)
            self.assertNotIn("parfum", joined)
        self.assertGreater(data["excluded_unknown_ingredients_count"], 0)

    # 14 & 15. New-user vs Existing-user workflows
    def test_10_new_and_existing_user_workflows(self):
        # New user
        resp_new = self.client.post(
            "/api/recommendations",
            json={
                "skin_type": "Dry",
                "min_budget": 1000,
                "max_budget": 6000,
                "preferred_ingredients": ["Ceramide"],
                "avoid_ingredients": ["Fragrance"],
                "liked_products": [],
            },
        )
        self.assertEqual(resp_new.status_code, 200)
        d_new = resp_new.get_json()
        self.assertEqual(d_new["user_type"], "new")
        self.assertEqual(d_new["model_strategy"], "skin_aware_hybrid")

        # Existing user with liked products
        resp_ex = self.client.post(
            "/api/recommendations",
            json={
                "skin_type": "Dry",
                "liked_products": ["P248407", "P394624"],
                "limit": 10,
            },
        )
        self.assertEqual(resp_ex.status_code, 200)
        d_ex = resp_ex.get_json()
        self.assertEqual(d_ex["user_type"], "existing")
        self.assertEqual(d_ex["model_strategy"], "validation_tuned_hybrid")
        self.assertEqual(d_ex["weights_used"], {"content": 0.45, "review": 0.55, "skin_explicit": 0.0, "skin_cust": 0.0})
        rec_pids = [r["product_id"] for r in d_ex["recommendations"]]
        self.assertNotIn("P248407", rec_pids)
        self.assertNotIn("P394624", rec_pids)

    # 16. Cold-start product handling
    def test_11_cold_start_products_eligible_and_no_fabricated_ratings(self):
        # Existing user who liked P441101 (The Dewy Skin Cream) should surface cold-start P481168 (Mini)
        resp = self.client.post(
            "/api/recommendations",
            json={"liked_products": ["P441101"], "limit": 10},
        )
        self.assertEqual(resp.status_code, 200)
        recs = resp.get_json()["recommendations"]
        cold_hits = [r for r in recs if r["product_id"] == "P481168"]
        self.assertEqual(len(cold_hits), 1)
        cs = cold_hits[0]
        self.assertTrue(cs["is_cold_start"])
        self.assertFalse(cs["has_reviews"])
        self.assertIsNone(cs["rating"])
        self.assertIsNone(cs["review_quality_score"])
        self.assertGreater(cs["recommendation_score"], 0.0)

    # 17, 18, 19. Invalid inputs, missing fields, invalid product IDs
    def test_12_invalid_inputs_missing_fields_and_invalid_ids(self):
        # Empty JSON -> missing required personalization fields -> 400
        r_empty = self.client.post("/api/recommendations", json={})
        self.assertEqual(r_empty.status_code, 400)
        self.assertFalse(r_empty.get_json()["success"])

        # Non-JSON body
        r_nonjson = self.client.post("/api/recommendations", data="not json", content_type="text/plain")
        self.assertEqual(r_nonjson.status_code, 400)

        # Invalid skin_type
        r_bad_st = self.client.post("/api/recommendations", json={"skin_type": "alien"})
        self.assertEqual(r_bad_st.status_code, 400)

        # min_budget > max_budget
        r_bad_budget = self.client.post(
            "/api/recommendations", json={"skin_type": "Dry", "min_budget": 5000, "max_budget": 1000}
        )
        self.assertEqual(r_bad_budget.status_code, 400)

        # Negative budget
        r_neg_budget = self.client.post(
            "/api/recommendations", json={"skin_type": "Dry", "min_budget": -100}
        )
        self.assertEqual(r_neg_budget.status_code, 400)

        # Invalid liked_products ID
        r_bad_liked = self.client.post(
            "/api/recommendations", json={"liked_products": ["NON_EXISTENT_PID"]}
        )
        self.assertEqual(r_bad_liked.status_code, 400)

        # Invalid product ID on GET endpoints -> 404
        r_404_det = self.client.get("/api/products/INVALID_999")
        self.assertEqual(r_404_det.status_code, 404)
        r_404_sim = self.client.get("/api/products/INVALID_999/similar")
        self.assertEqual(r_404_sim.status_code, 404)

    # 20. Empty recommendation results
    def test_13_empty_recommendation_results(self):
        resp = self.client.post(
            "/api/recommendations",
            json={"skin_type": "Dry", "min_budget": 1, "max_budget": 10},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["total_results"], 0)
        self.assertEqual(data["recommendations"], [])

    # 21. Missing and corrupted model artifacts
    def test_14_missing_and_corrupted_model_artifacts(self):
        # Missing model path
        app_missing = create_app({"model_path": os.path.join(BASE_DIR, "models", "does_not_exist.pkl")})
        c_missing = app_missing.test_client()
        r_health = c_missing.get("/api/health")
        self.assertEqual(r_health.status_code, 503)
        self.assertFalse(r_health.get_json()["model_loaded"])
        r_rec = c_missing.post("/api/recommendations", json={"skin_type": "Dry"})
        self.assertEqual(r_rec.status_code, 503)
        self.assertFalse(r_rec.get_json()["success"])

        # Corrupted pickle artifact
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp.write(b"not a valid pickle file")
            bad_pkl_path = tmp.name
        try:
            app_bad = create_app({"model_path": bad_pkl_path})
            c_bad = app_bad.test_client()
            r_health2 = c_bad.get("/api/health")
            self.assertEqual(r_health2.status_code, 503)
            self.assertIn("Failed to load model artifact", r_health2.get_json()["error"])
        finally:
            if os.path.exists(bad_pkl_path):
                os.remove(bad_pkl_path)

    # 22. API response structure & strict JSON validity (no NaN tokens)
    def test_15_strict_json_validity_and_schema(self):
        resp = self.client.post(
            "/api/recommendations",
            json={"skin_type": "Oily", "preferred_ingredients": ["Niacinamide"], "limit": 10},
        )
        raw_text = resp.get_data(as_text=True)
        self.assertNotIn("NaN", raw_text)
        parsed = json.loads(raw_text)
        expected_top_keys = {
            "success", "message", "user_type", "model_strategy", "weights_used",
            "skin_type", "budget_filter_inr", "preferred_ingredients",
            "avoid_ingredients", "liked_products", "total_results", "recommendations",
        }
        self.assertTrue(expected_top_keys.issubset(set(parsed.keys())))
        for rec in parsed["recommendations"]:
            for req_key in (
                "product_id", "product_name", "brand_name", "price_inr",
                "price_usd", "rating", "ingredients", "recommendation_score",
            ):
                self.assertIn(req_key, rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
