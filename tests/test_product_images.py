"""Verification tests for the 404 moisturisers product image manifest and local assets."""

import hashlib
import json
import os
import re
import unittest

import pandas as pd
from PIL import Image

from backend.app import create_app
from backend.config import BASE_DIR

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MANIFEST_PATH = os.path.join(FRONTEND_DIR, "assets", "images", "product_image_manifest.json")
JS_PATH = os.path.join(FRONTEND_DIR, "js", "productImages.js")
CSV_PATH = os.path.join(BASE_DIR, "dataset", "processed", "moisturisers.csv")


class ProductImageEnhancementTestCase(unittest.TestCase):
    """Verify product-ID mapping, image integrity, zero duplicates, and gallery markup."""

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(CSV_PATH, dtype={"product_id": str})
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            cls.manifest_doc = json.load(f)
        cls.products_manifest = cls.manifest_doc["products"]
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_01_all_404_products_inspected_and_mapped(self):
        expected_ids = set(self.df["product_id"].tolist())
        manifest_ids = set(self.products_manifest.keys())
        self.assertEqual(len(expected_ids), 404)
        self.assertEqual(manifest_ids, expected_ids)

    def test_02_every_local_image_valid_unique_and_non_empty(self):
        seen_hashes = {}
        seen_paths = set()
        for pid, entry in self.products_manifest.items():
            main_rel = entry.get("main_image")
            sec_rel = entry.get("secondary_image")
            sources = entry.get("sources", [])
            if entry["status"] == "two_images":
                self.assertEqual(len(sources), 2)
                self.assertIsNotNone(main_rel)
                self.assertIsNotNone(sec_rel)
            elif entry["status"] == "one_image":
                self.assertEqual(len(sources), 1)
                self.assertIsNotNone(main_rel)
                self.assertIsNone(sec_rel)
            else:
                self.assertEqual(entry["status"], "fallback")
                self.assertEqual(len(sources), 0)
                self.assertIsNone(main_rel)
                self.assertIsNone(sec_rel)

            for src in sources:
                rel = src["local_path"]
                self.assertNotIn(rel, seen_paths, f"Duplicate local path {rel}")
                seen_paths.add(rel)

                abs_path = os.path.join(FRONTEND_DIR, rel.replace("/", os.sep))
                self.assertTrue(os.path.isfile(abs_path), f"Missing local image file: {abs_path}")

                # Verify valid PIL image & non-trivial resolution
                with Image.open(abs_path) as im:
                    im.verify()
                with Image.open(abs_path) as im2:
                    w, h = im2.size
                    self.assertGreaterEqual(min(w, h), 85)
                    self.assertGreaterEqual(max(w, h), 180)

                # Verify unique SHA-256 across all 404 products (never reused across products)
                with open(abs_path, "rb") as bf:
                    sha = hashlib.sha256(bf.read()).hexdigest()
                self.assertEqual(sha, src["sha256"])
                self.assertNotIn(
                    sha,
                    seen_hashes,
                    f"Duplicate image hash for {pid} also claimed by {seen_hashes.get(sha)}",
                )
                seen_hashes[sha] = pid
                self.assertTrue(src.get("source_url", "").startswith("http"))

    def test_03_product_images_js_matches_manifest_and_exports_helpers(self):
        with open(JS_PATH, "r", encoding="utf-8") as f:
            js_text = f.read()
        self.assertIn("PRODUCT_IMAGE_MAP", js_text)
        self.assertIn("resolveProductImages", js_text)
        self.assertIn("resolveProductImage", js_text)

        # Extract JSON block inside PRODUCT_IMAGE_MAP = Object.freeze({...});
        m = re.search(r"Object\.freeze\((\{.*\})\);", js_text, re.S)
        self.assertIsNotNone(m, "Could not parse PRODUCT_IMAGE_MAP JSON")
        js_map = json.loads(m.group(1))

        verified_entries = {
            pid: entry
            for pid, entry in self.products_manifest.items()
            if entry["image_count"] > 0
        }
        self.assertEqual(set(js_map.keys()), set(verified_entries.keys()))
        for pid, entry in verified_entries.items():
            self.assertEqual(js_map[pid]["main"], entry["main_image"])
            self.assertEqual(js_map[pid]["secondary"], entry["secondary_image"])

    def test_04_flask_serves_sample_main_and_secondary_images_and_detail_gallery(self):
        two_img_samples = [
            e for e in self.products_manifest.values() if e["status"] == "two_images"
        ][:5]
        self.assertGreaterEqual(len(two_img_samples), 1)
        for sample in two_img_samples:
            with self.client.get("/" + sample["main_image"]) as r1:
                self.assertEqual(r1.status_code, 200)
            with self.client.get("/" + sample["secondary_image"]) as r2:
                self.assertEqual(r2.status_code, 200)

        with open(os.path.join(FRONTEND_DIR, "js", "components.js"), "r", encoding="utf-8") as f:
            comp_js = f.read()
        self.assertIn("detail-gallery-stage", comp_js)
        self.assertIn("detail-thumb-btn", comp_js)

        with open(os.path.join(FRONTEND_DIR, "js", "pages", "productDetail.js"), "r", encoding="utf-8") as f:
            pd_js = f.read()
        self.assertIn("detail-gallery", pd_js)

    def test_05_phase9_recovery_and_no_orphaned_image_files(self):
        products_dir = os.path.join(FRONTEND_DIR, "assets", "images", "products")
        disk_files = {
            f"assets/images/products/{fn}"
            for fn in os.listdir(products_dir)
            if os.path.isfile(os.path.join(products_dir, fn))
        }
        manifest_paths = {
            src["local_path"]
            for entry in self.products_manifest.values()
            for src in entry.get("sources", [])
        }
        self.assertEqual(disk_files, manifest_paths)

        recovered = [
            e for e in self.products_manifest.values() if e.get("recovered_in_phase9")
        ]
        self.assertGreaterEqual(len(recovered), 1)
        for sample in recovered[:5]:
            with self.client.get("/" + sample["main_image"]) as resp:
                self.assertEqual(resp.status_code, 200)
            if sample["secondary_image"]:
                with self.client.get("/" + sample["secondary_image"]) as resp2:
                    self.assertEqual(resp2.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
