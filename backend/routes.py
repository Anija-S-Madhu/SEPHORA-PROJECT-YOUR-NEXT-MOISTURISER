"""Flask API routes for SEPHORA - Predict Your Next Moisturiser."""

from typing import Optional
from flask import Blueprint, current_app, jsonify, request, session

from .recommendation_service import RecommendationService
from .validators import (
    APIValidationError,
    validate_positive_int_param,
    validate_recommendation_payload,
)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _get_service() -> RecommendationService:
    service: Optional[RecommendationService] = current_app.extensions.get("recommendation_service")
    if service is None:
        load_error = current_app.extensions.get(
            "model_load_error", "Recommendation service is unavailable."
        )
        raise APIValidationError(
            f"Recommendation engine unavailable: {load_error}",
            status_code=503,
        )
    return service


@api_bp.route("/health", methods=["GET"])
def health_check():
    """Return application status and ML model loading status."""
    service: Optional[RecommendationService] = current_app.extensions.get("recommendation_service")
    if service is None:
        return (
            jsonify(
                {
                    "success": False,
                    "status": "degraded",
                    "model_loaded": False,
                    "api_available": True,
                    "error": current_app.extensions.get(
                        "model_load_error", "Model artifacts failed to load."
                    ),
                }
            ),
            503,
        )
    return jsonify(service.get_health_status()), 200


@api_bp.route("/products", methods=["GET"])
def get_products():
    """Return paginated list of moisturisers with optional filters."""
    service = _get_service()
    cfg = service.config

    page = validate_positive_int_param(
        request.args.get("page"), "page", default=1, max_val=1000
    )
    per_page = validate_positive_int_param(
        request.args.get("per_page"),
        "per_page",
        default=cfg.default_page_size,
        max_val=cfg.max_page_size,
    )

    def _opt_float(param_name: str) -> Optional[float]:
        raw = request.args.get(param_name)
        if raw is None or raw == "":
            return None
        try:
            val = float(raw)
        except ValueError as exc:
            raise APIValidationError(f"Query parameter '{param_name}' must be numeric.") from exc
        if val < 0:
            raise APIValidationError(f"Query parameter '{param_name}' must be >= 0.")
        return val

    min_budget = _opt_float("min_budget")
    max_budget = _opt_float("max_budget")
    if min_budget is not None and max_budget is not None and min_budget > max_budget:
        raise APIValidationError("'min_budget' cannot be greater than 'max_budget'.")

    sort_by = request.args.get("sort_by", "review_count").strip().lower()
    allowed_sorts = {"review_count", "price_asc", "price_desc", "rating", "name"}
    if sort_by not in allowed_sorts:
        raise APIValidationError(
            f"Unsupported sort_by '{sort_by}'. Allowed: {sorted(allowed_sorts)}."
        )

    result = service.list_products(
        page=page,
        per_page=per_page,
        brand=request.args.get("brand"),
        tertiary_category=request.args.get("tertiary_category"),
        skin_type=request.args.get("skin_type"),
        min_budget=min_budget,
        max_budget=max_budget,
        search=request.args.get("search"),
        sort_by=sort_by,
    )
    return jsonify(result), 200


@api_bp.route("/products/<product_id>", methods=["GET"])
def get_product_detail(product_id: str):
    """Return detailed information for a specific moisturiser product_id."""
    service = _get_service()
    return jsonify(service.get_product_details(product_id)), 200


@api_bp.route("/products/<product_id>/similar", methods=["GET"])
def get_similar_products(product_id: str):
    """Return content-similar moisturisers for a given product_id."""
    service = _get_service()
    cfg = service.config
    limit = validate_positive_int_param(
        request.args.get("limit"),
        "limit",
        default=cfg.default_similar_limit,
        max_val=cfg.max_similar_limit,
    )
    return jsonify(service.get_similar_products(product_id, limit=limit)), 200


@api_bp.route("/filters", methods=["GET"])
def get_filters():
    """Return dynamically extracted filter options from the actual datasets."""
    service = _get_service()
    return jsonify(service.get_available_filters()), 200


@api_bp.route("/recommendations", methods=["POST"])
def create_recommendations():
    """Generate personalised facial moisturiser recommendations."""
    service = _get_service()
    cfg = service.config

    if not request.is_json:
        raise APIValidationError(
            "Request Content-Type must be 'application/json' with a JSON body."
        )
    payload = request.get_json(silent=True)
    if payload is None:
        raise APIValidationError("Malformed or empty JSON payload.")

    validated = validate_recommendation_payload(
        payload=payload,
        supported_skin_types=cfg.supported_skin_types,
        valid_product_ids=service.valid_product_ids,
        default_limit=cfg.default_recommendation_limit,
        max_limit=cfg.max_recommendation_limit,
    )
    result = service.recommend(validated)

    # Persist preferences & query history if an authenticated user session is active
    user_id = session.get("user_id")
    db = current_app.extensions.get("database_manager")
    if user_id and db is not None and db.get_user_by_id(int(user_id)) is not None:
        db.upsert_user_preferences(int(user_id), validated)
        top_pids = [r["product_id"] for r in result.get("recommendations", [])]
        db.record_recommendation_history(
            user_id=int(user_id),
            validated_query=validated,
            top_product_ids=top_pids,
            total_results=result.get("total_results", 0),
        )

    return jsonify(result), 200
