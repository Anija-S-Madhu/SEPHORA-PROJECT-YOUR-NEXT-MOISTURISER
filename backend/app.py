"""Flask application factory and entrypoint for SEPHORA - Predict Your Next Moisturiser."""

import os
from datetime import timedelta
from typing import Dict, Optional
from flask import Flask, jsonify, send_from_directory

from .auth_routes import auth_bp, user_bp
from .config import BASE_DIR, BackendConfig
from .database import DatabaseManager, get_or_create_secret_key
from .model_loader import ModelLoadError, load_model_bundle
from .recommendation_service import RecommendationService
from .routes import api_bp
from .validators import APIValidationError

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")


def create_app(config_overrides: Optional[Dict] = None) -> Flask:
    """Create and configure the Flask application, loading ML artifacts once at startup."""
    app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
    app.json.sort_keys = False

    config = BackendConfig.from_overrides(config_overrides)
    app.extensions["backend_config"] = config

    app.secret_key = get_or_create_secret_key(config.database_path, config.secret_key)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=14)

    db_manager = DatabaseManager(config.database_path)
    app.extensions["database_manager"] = db_manager

    try:
        bundle = load_model_bundle(config)
        service = RecommendationService(bundle=bundle, config=config)
        app.extensions["recommendation_service"] = service
        app.extensions["model_load_error"] = None
    except ModelLoadError as exc:
        app.extensions["recommendation_service"] = None
        app.extensions["model_load_error"] = str(exc)

    app.register_blueprint(api_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(user_bp)

    @app.route("/", methods=["GET"])
    def serve_frontend_index():
        """Serve the Phase 7 frontend SPA entry page."""
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.after_request
    def _add_cors_headers(response):
        origin = request_origin = None
        try:
            from flask import request
            request_origin = request.headers.get("Origin")
        except Exception:
            request_origin = None
        if request_origin:
            response.headers["Access-Control-Allow-Origin"] = request_origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Vary"] = "Origin"
        else:
            response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        return response

    @app.errorhandler(APIValidationError)
    def _handle_validation_error(err: APIValidationError):
        body = {"success": False, "error": err.message}
        if err.details:
            body["details"] = err.details
        return jsonify(body), err.status_code

    @app.errorhandler(404)
    def _handle_not_found(_err):
        return jsonify({"success": False, "error": "Requested endpoint was not found."}), 404

    @app.errorhandler(405)
    def _handle_method_not_allowed(_err):
        return jsonify({"success": False, "error": "HTTP method not allowed for this endpoint."}), 405

    @app.errorhandler(500)
    def _handle_internal_error(_err):
        return jsonify({"success": False, "error": "Internal server error."}), 500

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
