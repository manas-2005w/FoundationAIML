"""Flask application factory."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify

from app.prediction_service import ModelRegistry
from app.validators import ValidationError


def create_app() -> Flask:
    root = Path(__file__).resolve().parent.parent
    app = Flask(
        __name__,
        template_folder=str(root / "templates"),
        static_folder=str(root / "static"),
    )
    app.config["PROJECT_ROOT"] = root
    app.config["MODEL_REGISTRY"] = ModelRegistry(root)
    from app.routes import bp

    app.register_blueprint(bp)

    @app.errorhandler(ValidationError)
    def handle_validation(err: ValidationError):
        return jsonify({"error": err.message}), err.status

    return app
