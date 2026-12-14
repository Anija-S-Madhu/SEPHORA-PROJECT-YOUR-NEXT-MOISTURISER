"""SQLite persistent storage for users, saved products, preferences, and recommendation history."""

import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_or_create_secret_key(database_path: str, configured_key: Optional[str] = None) -> str:
    """Return configured secret key or persist a durable secret key alongside the SQLite DB."""
    if configured_key:
        return configured_key
    db_dir = os.path.dirname(os.path.abspath(database_path))
    os.makedirs(db_dir, exist_ok=True)
    key_path = os.path.join(db_dir, ".flask_secret")
    if os.path.isfile(key_path):
        with open(key_path, "r", encoding="utf-8") as f:
            existing = f.read().strip()
        if existing:
            return existing
    new_key = secrets.token_hex(32)
    with open(key_path, "w", encoding="utf-8") as f:
        f.write(new_key)
    return new_key


class DatabaseManager:
    """Thread-safe SQLite manager with strict per-user scoping."""

    def __init__(self, database_path: str):
        self.database_path = os.path.abspath(database_path)
        db_dir = os.path.dirname(self.database_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables if they do not exist (safe and idempotent across restarts)."""
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    product_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, product_id),
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_id INTEGER PRIMARY KEY,
                    skin_type TEXT,
                    min_budget REAL,
                    max_budget REAL,
                    preferred_ingredients_json TEXT NOT NULL DEFAULT '[]',
                    avoid_ingredients_json TEXT NOT NULL DEFAULT '[]',
                    liked_products_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    skin_type TEXT,
                    min_budget REAL,
                    max_budget REAL,
                    preferred_ingredients_json TEXT NOT NULL,
                    avoid_ingredients_json TEXT NOT NULL,
                    liked_products_json TEXT NOT NULL,
                    top_product_ids_json TEXT NOT NULL,
                    total_results INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # User Account Operations
    # ------------------------------------------------------------------
    def create_user(self, full_name: str, email: str, password_hash: str) -> Dict[str, Any]:
        """Insert a new user; raises sqlite3.IntegrityError on duplicate email."""
        now = _utc_now_iso()
        norm_email = email.strip().lower()
        clean_name = full_name.strip()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, norm_email, password_hash, now, now),
            )
            conn.commit()
            user_id = cursor.lastrowid
        return {
            "id": int(user_id),
            "full_name": clean_name,
            "email": norm_email,
            "created_at": now,
        }

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        norm_email = email.strip().lower()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, password_hash, created_at, updated_at FROM users WHERE email = ?",
                (norm_email,),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, created_at, updated_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Strict Per-User Saved Products
    # ------------------------------------------------------------------
    def get_saved_product_ids(self, user_id: int) -> List[str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT product_id FROM saved_products WHERE user_id = ? ORDER BY created_at DESC",
                (int(user_id),),
            ).fetchall()
        return [str(r["product_id"]) for r in rows]

    def add_saved_product(self, user_id: int, product_id: str) -> bool:
        """Save product_id for user_id; returns True if newly inserted, False if already saved."""
        now = _utc_now_iso()
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO saved_products (user_id, product_id, created_at)
                VALUES (?, ?, ?)
                """,
                (int(user_id), str(product_id), now),
            )
            conn.commit()
            return cursor.rowcount > 0

    def remove_saved_product(self, user_id: int, product_id: str) -> bool:
        """Delete saved product strictly for user_id."""
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM saved_products WHERE user_id = ? AND product_id = ?",
                (int(user_id), str(product_id)),
            )
            conn.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Strict Per-User Preferences & History
    # ------------------------------------------------------------------
    def get_user_preferences(self, user_id: int) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT skin_type, min_budget, max_budget,
                       preferred_ingredients_json, avoid_ingredients_json,
                       liked_products_json, updated_at
                FROM user_preferences WHERE user_id = ?
                """,
                (int(user_id),),
            ).fetchone()
        if not row:
            return None
        return {
            "skin_type": row["skin_type"],
            "min_budget": row["min_budget"],
            "max_budget": row["max_budget"],
            "preferred_ingredients": json.loads(row["preferred_ingredients_json"]),
            "avoid_ingredients": json.loads(row["avoid_ingredients_json"]),
            "liked_products": json.loads(row["liked_products_json"]),
            "updated_at": row["updated_at"],
        }

    def upsert_user_preferences(self, user_id: int, prefs: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now_iso()
        pref_ings = json.dumps(prefs.get("preferred_ingredients") or [])
        avoid_ings = json.dumps(prefs.get("avoid_ingredients") or [])
        liked_pids = json.dumps(prefs.get("liked_products") or [])
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences (
                    user_id, skin_type, min_budget, max_budget,
                    preferred_ingredients_json, avoid_ingredients_json,
                    liked_products_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    skin_type = excluded.skin_type,
                    min_budget = excluded.min_budget,
                    max_budget = excluded.max_budget,
                    preferred_ingredients_json = excluded.preferred_ingredients_json,
                    avoid_ingredients_json = excluded.avoid_ingredients_json,
                    liked_products_json = excluded.liked_products_json,
                    updated_at = excluded.updated_at
                """,
                (
                    int(user_id),
                    prefs.get("skin_type"),
                    prefs.get("min_budget"),
                    prefs.get("max_budget"),
                    pref_ings,
                    avoid_ings,
                    liked_pids,
                    now,
                ),
            )
            conn.commit()
        return self.get_user_preferences(user_id) or {}

    def record_recommendation_history(
        self,
        user_id: int,
        validated_query: Dict[str, Any],
        top_product_ids: List[str],
        total_results: int,
    ) -> None:
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO recommendation_history (
                    user_id, skin_type, min_budget, max_budget,
                    preferred_ingredients_json, avoid_ingredients_json,
                    liked_products_json, top_product_ids_json, total_results, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(user_id),
                    validated_query.get("skin_type"),
                    validated_query.get("min_budget"),
                    validated_query.get("max_budget"),
                    json.dumps(validated_query.get("preferred_ingredients") or []),
                    json.dumps(validated_query.get("avoid_ingredients") or []),
                    json.dumps(validated_query.get("liked_products") or []),
                    json.dumps(top_product_ids),
                    int(total_results),
                    now,
                ),
            )
            conn.commit()

    def get_recommendation_history(self, user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, skin_type, min_budget, max_budget,
                       preferred_ingredients_json, avoid_ingredients_json,
                       liked_products_json, top_product_ids_json, total_results, created_at
                FROM recommendation_history
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(user_id), int(limit)),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "skin_type": r["skin_type"],
                "min_budget": r["min_budget"],
                "max_budget": r["max_budget"],
                "preferred_ingredients": json.loads(r["preferred_ingredients_json"]),
                "avoid_ingredients": json.loads(r["avoid_ingredients_json"]),
                "liked_products": json.loads(r["liked_products_json"]),
                "top_product_ids": json.loads(r["top_product_ids_json"]),
                "total_results": int(r["total_results"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
