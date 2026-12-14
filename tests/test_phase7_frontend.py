"""Phase 7 Frontend Static, Serving, Palette, and Content Integrity Tests."""

import os
import unittest

from backend.app import create_app
from backend.config import BASE_DIR

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")


class Phase7FrontendTestCase(unittest.TestCase):
    """Verify Flask frontend serving, required assets, brand palette, and authenticity rules."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_01_root_serves_index_html(self):
        with self.client.get("/") as resp:
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("SEPHORA", html)
            self.assertIn("Care That Feels Like You.", html)

    def test_02_all_frontend_assets_served(self):
        assets = [
            "/css/styles.css",
            "/assets/images/hero-sephora.jpg",
            "/assets/images/login-skincare.jpg",
            "/js/main.js",
            "/js/api.js",
            "/js/state.js",
            "/js/productImages.js",
            "/js/components.js",
            "/js/pages/home.js",
            "/js/pages/auth.js",
            "/js/pages/quiz.js",
            "/js/pages/results.js",
            "/js/pages/productDetail.js",
            "/js/pages/compare.js",
            "/js/pages/about.js",
        ]
        for asset in assets:
            with self.client.get(asset) as resp:
                self.assertEqual(resp.status_code, 200, f"Failed serving {asset}")

    def test_02b_hero_uses_actual_sephora_photo_and_no_duplicate_product_images(self):
        with open(os.path.join(FRONTEND_DIR, "js", "pages", "home.js"), "r", encoding="utf-8") as f:
            home_js = f.read()
        self.assertIn("assets/images/hero-sephora.jpg", home_js)
        self.assertNotIn("hero3d.js", home_js)

        with open(os.path.join(FRONTEND_DIR, "js", "productImages.js"), "r", encoding="utf-8") as f:
            img_js = f.read()
        self.assertIn("PRODUCT_IMAGE_MAP", img_js)
        # Hero photo must never be reused inside product card mapping
        self.assertNotIn("hero-sephora.jpg", img_js)

        with open(os.path.join(FRONTEND_DIR, "js", "pages", "auth.js"), "r", encoding="utf-8") as f:
            auth_js = f.read()
        self.assertIn("assets/images/login-skincare.jpg", auth_js)
        self.assertNotIn("auth-3d-ornament", auth_js)

        with open(os.path.join(FRONTEND_DIR, "css", "styles.css"), "r", encoding="utf-8") as f:
            css = f.read()
        self.assertNotIn(".auth-3d-ornament", css)
        self.assertIn("object-fit: contain", css)

    def test_03_palette_and_reduced_motion_present(self):
        with open(os.path.join(FRONTEND_DIR, "css", "styles.css"), "r", encoding="utf-8") as f:
            css = f.read()
        for hex_code in ("#F8F4EF", "#E8C8C5", "#D8C3A5", "#C99596", "#FFFEFC", "#493A36"):
            self.assertIn(hex_code, css)
        self.assertIn("prefers-reduced-motion", css)

    def test_04_forbidden_terms_and_fake_images_absent(self):
        forbidden_phrases = ("beauty intelligence", "intelligent skincare", "smart beauty")
        fake_img_domains = ("unsplash.com", "pexels.com", "shutterstock", "sephora.com/productimages")

        for root, _, files in os.walk(FRONTEND_DIR):
            for fname in files:
                if not fname.endswith((".html", ".css", ".js")):
                    continue
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read().lower()
                for phrase in forbidden_phrases:
                    self.assertNotIn(phrase, content, f"Forbidden phrase '{phrase}' in {fpath}")
                for domain in fake_img_domains:
                    self.assertNotIn(domain, content, f"Fake image domain '{domain}' in {fpath}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
