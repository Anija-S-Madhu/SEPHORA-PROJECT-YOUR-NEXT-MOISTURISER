"""Request validation utilities for the recommendation and product APIs."""

from typing import Any, Dict, List, Optional, Set


class APIValidationError(Exception):
    """Raised when incoming request data fails schema or domain validation."""

    def __init__(self, message: str, status_code: int = 400, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}


def _validate_string_list(value: Any, field_name: str) -> List[str]:
    """Validate that an input field is a list of non-empty strings."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise APIValidationError(
            f"Field '{field_name}' must be a list of strings.",
            details={"field": field_name},
        )
    cleaned: List[str] = []
    seen: Set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise APIValidationError(
                f"All entries in '{field_name}' must be strings.",
                details={"field": field_name},
            )
        stripped = item.strip()
        if not stripped:
            raise APIValidationError(
                f"Field '{field_name}' cannot contain empty strings.",
                details={"field": field_name},
            )
        low = stripped.lower()
        if low not in seen:
            seen.add(low)
            cleaned.append(stripped)
    return cleaned


def _validate_number(value: Any, field_name: str, minimum: float = 0.0) -> Optional[float]:
    """Validate optional numeric fields (reject booleans, NaN/Inf, negative numbers)."""
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise APIValidationError(
            f"Field '{field_name}' must be a numeric value.",
            details={"field": field_name},
        )
    num = float(value)
    if num != num or num in (float("inf"), float("-inf")):
        raise APIValidationError(
            f"Field '{field_name}' must be a finite number.",
            details={"field": field_name},
        )
    if num < minimum:
        raise APIValidationError(
            f"Field '{field_name}' must be >= {minimum}.",
            details={"field": field_name},
        )
    return num


def validate_recommendation_payload(
    payload: Any,
    supported_skin_types: tuple,
    valid_product_ids: Set[str],
    default_limit: int = 10,
    max_limit: int = 100,
) -> Dict[str, Any]:
    """Validate and normalize the JSON payload for POST /api/recommendations."""
    if not isinstance(payload, dict):
        raise APIValidationError("Request body must be a valid JSON object.")

    # Skin type validation
    raw_skin_type = payload.get("skin_type")
    skin_type: Optional[str] = None
    if raw_skin_type is not None and str(raw_skin_type).strip() != "":
        if not isinstance(raw_skin_type, str):
            raise APIValidationError("Field 'skin_type' must be a string.", details={"field": "skin_type"})
        normalized_st = raw_skin_type.strip().lower()
        if normalized_st not in supported_skin_types:
            raise APIValidationError(
                f"Unsupported skin_type '{raw_skin_type}'. Supported values: {list(supported_skin_types)}.",
                details={"field": "skin_type", "supported_skin_types": list(supported_skin_types)},
            )
        skin_type = normalized_st

    # Budget validation (INR)
    min_budget = _validate_number(payload.get("min_budget"), "min_budget", minimum=0.0)
    max_budget = _validate_number(payload.get("max_budget"), "max_budget", minimum=0.0)
    if min_budget is not None and max_budget is not None and min_budget > max_budget:
        raise APIValidationError(
            "Field 'min_budget' cannot be greater than 'max_budget'.",
            details={"min_budget": min_budget, "max_budget": max_budget},
        )

    # Ingredients & liked products
    preferred_ingredients = _validate_string_list(
        payload.get("preferred_ingredients"), "preferred_ingredients"
    )
    avoid_ingredients = _validate_string_list(
        payload.get("avoid_ingredients"), "avoid_ingredients"
    )
    liked_products = _validate_string_list(
        payload.get("liked_products"), "liked_products"
    )

    if liked_products:
        invalid_pids = [pid for pid in liked_products if pid not in valid_product_ids]
        if invalid_pids:
            raise APIValidationError(
                f"Unknown product_id(s) in 'liked_products': {invalid_pids}.",
                details={"field": "liked_products", "invalid_product_ids": invalid_pids},
            )

    # Require at least one personalization signal
    if skin_type is None and not liked_products and not preferred_ingredients:
        raise APIValidationError(
            "Missing required personalization input: provide at least one of "
            "'skin_type', 'liked_products', or 'preferred_ingredients'.",
            details={"required_any_of": ["skin_type", "liked_products", "preferred_ingredients"]},
        )

    # Limit / top_k
    raw_limit = payload.get("limit", payload.get("top_k", default_limit))
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        raise APIValidationError("Field 'limit' must be an integer.", details={"field": "limit"})
    if raw_limit < 1 or raw_limit > max_limit:
        raise APIValidationError(
            f"Field 'limit' must be between 1 and {max_limit}.",
            details={"field": "limit", "min": 1, "max": max_limit},
        )

    return {
        "skin_type": skin_type,
        "min_budget": min_budget,
        "max_budget": max_budget,
        "preferred_ingredients": preferred_ingredients,
        "avoid_ingredients": avoid_ingredients,
        "liked_products": liked_products,
        "limit": raw_limit,
    }


def validate_positive_int_param(raw_val: Optional[str], name: str, default: int, max_val: int) -> int:
    """Validate integer query parameter (e.g., page, per_page, limit)."""
    if raw_val is None or raw_val == "":
        return default
    try:
        val = int(raw_val)
    except ValueError as exc:
        raise APIValidationError(f"Query parameter '{name}' must be an integer.") from exc
    if val < 1 or val > max_val:
        raise APIValidationError(
            f"Query parameter '{name}' must be between 1 and {max_val}."
        )
    return val
