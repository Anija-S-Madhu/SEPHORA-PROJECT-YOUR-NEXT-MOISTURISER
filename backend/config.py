"""Configuration settings for the Flask backend."""

import os
from dataclasses import dataclass
from typing import Dict, Optional


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class BackendConfig:
    """Immutable-style configuration container for paths and inference defaults."""

    model_path: str = os.path.join(BASE_DIR, "models", "content_based_model.pkl")
    metadata_path: str = os.path.join(BASE_DIR, "models", "recommendation_metadata.json")
    moisturisers_path: str = os.path.join(BASE_DIR, "dataset", "processed", "moisturisers.csv")
    product_features_path: str = os.path.join(
        BASE_DIR, "dataset", "processed", "features", "product_features.csv"
    )
    product_review_features_path: str = os.path.join(
        BASE_DIR, "dataset", "processed", "features", "product_review_features.csv"
    )
    ingredient_vocab_path: str = os.path.join(
        BASE_DIR, "dataset", "processed", "features", "ingredient_vocabulary.csv"
    )
    database_path: str = os.path.join(BASE_DIR, "database", "sephora_app.db")
    secret_key: Optional[str] = os.environ.get("SEPHORA_SECRET_KEY")

    supported_skin_types: tuple = ("dry", "oily", "combination", "normal")
    usd_to_inr_rate: float = 85.0
    price_note: str = (
        "INR prices are estimates converted from USD at 1 USD = 85.00 INR; "
        "not verified Indian retail prices."
    )
    default_recommendation_limit: int = 10
    max_recommendation_limit: int = 100
    default_page_size: int = 20
    max_page_size: int = 100
    default_similar_limit: int = 5
    max_similar_limit: int = 50
    bayesian_smoothing_m: float = 20.0

    @classmethod
    def from_overrides(cls, overrides: Optional[Dict] = None) -> "BackendConfig":
        """Create a BackendConfig instance with optional path/setting overrides."""
        cfg = cls()
        if not overrides:
            return cfg
        for key, value in overrides.items():
            if hasattr(cfg, key) and value is not None:
                setattr(cfg, key, value)
        return cfg
