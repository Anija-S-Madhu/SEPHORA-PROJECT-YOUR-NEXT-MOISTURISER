"""Authentication and per-user persistent data routes (SQLite + Flask session)."""

import re
import sqlite3
from typing import Any, Dict, Optional

from flask import Blueprint, current_app, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from .database import DatabaseManager
from .recommendation_service import RecommendationService
from .validators import APIValidationError, validate_recommendation_payload

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")
user_bp = Blueprint("user", __name__, url_prefix="/api/user")

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _get_db() -> DatabaseManager:
    db: Optional[DatabaseManager] = current_app.extensions.get("database_manager")
    if db is None:
        raise APIValidationError("Database service is unavailable.", status_code=503)
    return db


def _get_service() -> Optional[RecommendationService]:
    return current_app.extensions.get("recommendation_service")


def _require_authenticated_user() -> Dict[str, Any]:
    user_id = session.get("user_id")
    if not user_id:
        raise APIValidationError("Authentication required. Please log in.", status_code=401)
    db = _get_db()
    user = db.get_user_by_id(int(user_id))
    if not user:
        session.clear()
        raise APIValidationError("Session expired or user not found. Please log in again.", status_code=401)
    return user


def _json_payload() -> Dict[str, Any]:
    if not request.is_json:
        raise APIValidationError("Request Content-Type must be 'application/json'.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise APIValidationError("Request body must be a valid JSON object.")
    return payload


@auth_bp.route("/register", methods=["POST"])
def register():
    """Register a new persistent user account with hashed password."""
    payload = _json_payload()
    full_name = str(payload.get("full_name", "")).strip()
    email = str(payload.get("email", "")).strip().lower()
    password = payload.get("password")
    confirm_password = payload.get("confirm_password")
    terms_accepted = payload.get("terms_accepted", True)

    if len(full_name) < 2 or len(full_name) > 120:
        raise APIValidationError("Full name must be between 2 and 120 characters.", details={"field": "full_name"})
    if not email or not EMAIL_RE.match(email):
        raise APIValidationError("Please provide a valid email address.", details={"field": "email"})
    if not isinstance(password, str) or len(password) < 8:
        raise APIValidationError("Password must be at least 8 characters long.", details={"field": "password"})
    if confirm_password is not None and password != confirm_password:
        raise APIValidationError("Passwords do not match.", details={"field": "confirm_password"})
    if terms_accepted is False:
        raise APIValidationError("Please accept the terms and conditions.", details={"field": "terms_accepted"})

    db = _get_db()
    if db.get_user_by_email(email) is not None:
        raise APIValidationError(
            "An account with this email already exists.",
            status_code=409,
            details={"field": "email"},
        )

    pw_hash = generate_password_hash(password)
    try:
        user = db.create_user(full_name=full_name, email=email, password_hash=pw_hash)
    except sqlite3.IntegrityError as exc:
        raise APIValidationError(
            "An account with this email already exists.",
            status_code=409,
            details={"field": "email"},
        ) from exc

    session.clear()
    session["user_id"] = user["id"]
    session.permanent = True

    return (
        jsonify(
            {
                "success": True,
                "message": "Account created successfully.",
                "user": user,
            }
        ),
        201,
    )


@auth_bp.route("/login", methods=["POST"])
def login():
    """Authenticate an existing user against SQLite and start a session."""
    payload = _json_payload()
    email = str(payload.get("email", "")).strip().lower()
    password = payload.get("password")
    remember_me = bool(payload.get("remember_me", False))

    if not email or not EMAIL_RE.match(email):
        raise APIValidationError("Please enter a valid email address.", details={"field": "email"})
    if not isinstance(password, str) or not password:
        raise APIValidationError("Please enter your password.", details={"field": "password"})

    db = _get_db()
    user_row = db.get_user_by_email(email)
    if user_row is None or not check_password_hash(user_row["password_hash"], password):
        raise APIValidationError("Invalid email or password.", status_code=401)

    session.clear()
    session["user_id"] = int(user_row["id"])
    session.permanent = remember_me

    safe_user = {
        "id": int(user_row["id"]),
        "full_name": user_row["full_name"],
        "email": user_row["email"],
        "created_at": user_row["created_at"],
    }
    return jsonify({"success": True, "message": "Login successful.", "user": safe_user}), 200


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """Clear current authenticated session."""
    session.clear()
    return jsonify({"success": True, "message": "Logged out successfully."}), 200


@auth_bp.route("/me", methods=["GET"])
def current_user():
    """Return currently authenticated user profile or null when unauthenticated."""
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"success": True, "authenticated": False, "user": None}), 200
    db = _get_db()
    user = db.get_user_by_id(int(user_id))
    if not user:
        session.clear()
        return jsonify({"success": True, "authenticated": False, "user": None}), 200
    return jsonify({"success": True, "authenticated": True, "user": user}), 200


# ==============================================================================
# STRICTLY USER-ISOLATED PERSISTENT DATA ENDPOINTS
# ==============================================================================
@user_bp.route("/saved", methods=["GET"])
def get_saved_products():
    """Return saved moisturiser IDs and details strictly for the logged-in user."""
    user = _require_authenticated_user()
    db = _get_db()
    saved_ids = db.get_saved_product_ids(user["id"])

    service = _get_service()
    products = []
    if service is not None:
        for pid in saved_ids:
            idx = service.pid_to_idx.get(pid)
            if idx is not None:
                products.append(service._serialize_product(idx, include_details=False))

    return (
        jsonify(
            {
                "success": True,
                "user_id": user["id"],
                "saved_product_ids": saved_ids,
                "total_saved": len(saved_ids),
                "products": products,
            }
        ),
        200,
    )


@user_bp.route("/saved", methods=["POST"])
def save_product():
    """Persist a favourite product strictly under the authenticated user's ID."""
    user = _require_authenticated_user()
    payload = _json_payload()
    product_id = str(payload.get("product_id", "")).strip()
    if not product_id:
        raise APIValidationError("Field 'product_id' is required.", details={"field": "product_id"})

    service = _get_service()
    if service is None or product_id not in service.valid_product_ids:
        raise APIValidationError(
            f"Product '{product_id}' does not exist in the moisturiser catalog.",
            status_code=404,
            details={"product_id": product_id},
        )

    db = _get_db()
    created = db.add_saved_product(user["id"], product_id)
    saved_ids = db.get_saved_product_ids(user["id"])
    return (
        jsonify(
            {
                "success": True,
                "message": "Product saved." if created else "Product already saved.",
                "saved_product_ids": saved_ids,
            }
        ),
        201 if created else 200,
    )


@user_bp.route("/saved/<product_id>", methods=["DELETE"])
def unsave_product(product_id: str):
    """Remove a saved product strictly from the authenticated user's account."""
    user = _require_authenticated_user()
    db = _get_db()
    removed = db.remove_saved_product(user["id"], product_id.strip())
    saved_ids = db.get_saved_product_ids(user["id"])
    return (
        jsonify(
            {
                "success": True,
                "removed": removed,
                "saved_product_ids": saved_ids,
            }
        ),
        200,
    )


@user_bp.route("/preferences", methods=["GET"])
def get_preferences():
    """Retrieve saved skincare preferences strictly for the authenticated user."""
    user = _require_authenticated_user()
    db = _get_db()
    prefs = db.get_user_preferences(user["id"])
    return jsonify({"success": True, "preferences": prefs}), 200


@user_bp.route("/preferences", methods=["PUT"])
def update_preferences():
    """Save or update skincare preferences strictly for the authenticated user."""
    user = _require_authenticated_user()
    payload = _json_payload()
    service = _get_service()
    if service is None:
        raise APIValidationError("Recommendation service unavailable.", status_code=503)

    cfg = service.config
    validated = validate_recommendation_payload(
        payload=payload,
        supported_skin_types=cfg.supported_skin_types,
        valid_product_ids=service.valid_product_ids,
        default_limit=cfg.default_recommendation_limit,
        max_limit=cfg.max_recommendation_limit,
    )
    db = _get_db()
    saved = db.upsert_user_preferences(user["id"], validated)
    return jsonify({"success": True, "preferences": saved}), 200


@user_bp.route("/history", methods=["GET"])
def get_history():
    """Retrieve past recommendation queries strictly for the authenticated user."""
    user = _require_authenticated_user()
    db = _get_db()
    history = db.get_recommendation_history(user["id"])
    return jsonify({"success": True, "history": history, "total_items": len(history)}), 200
