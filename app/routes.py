"""HTML pages and JSON APIs."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from app.prediction_service import ModelRegistry
from app.validators import ValidationError, out_of_range_warnings, validate_mix_payload

bp = Blueprint("main", __name__)


def registry() -> ModelRegistry:
    return current_app.config["MODEL_REGISTRY"]


@bp.errorhandler(ValidationError)
def handle_validation(err: ValidationError):
    return jsonify({"error": err.message}), err.status


@bp.route("/")
def index():
    return render_template("index.html")


@bp.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@bp.route("/predict")
def predict_page():
    return render_template("predict.html")


@bp.route("/results")
def results_page():
    return render_template("results.html")


@bp.route("/model-comparison")
def comparison_page():
    return render_template("model_comparison.html")


@bp.route("/about")
def about_page():
    return render_template("about.html")


@bp.route("/api/health")
def api_health():
    return jsonify(registry().health())


@bp.route("/api/dashboard")
def api_dashboard():
    try:
        return jsonify(registry().dashboard_payload())
    except ValidationError as err:
        return jsonify({"error": err.message}), err.status


@bp.route("/api/models")
def api_models():
    meta = registry().metadata.get("models") or {}
    available = registry().available_models()
    payload = {
        key: {**info, "loaded": key in available}
        for key, info in meta.items()
    }
    for key in available:
        payload.setdefault(key, {"loaded": True, "display_name": key})
        payload[key]["loaded"] = True
    return jsonify(
        {
            "models": payload,
            "best_model_key": registry().metadata.get("best_model_key"),
            "evaluation_split": registry().metadata.get("evaluation_split"),
        }
    )


@bp.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    mix = validate_mix_payload(payload, require_model=False)
    result = registry().predict_one(mix, mix["model"])
    warnings = out_of_range_warnings(mix, registry().metadata.get("feature_ranges") or {})
    result["warnings"] = warnings
    result["not_laboratory_test"] = True
    return jsonify(result)


@bp.route("/api/compare", methods=["POST"])
def api_compare():
    payload = request.get_json(silent=True)
    mix = validate_mix_payload(payload, require_model=False)
    results = registry().predict_all(mix)
    warnings = out_of_range_warnings(mix, registry().metadata.get("feature_ranges") or {})
    return jsonify(
        {
            "inputs": {k: mix[k] for k in mix if k != "model"},
            "predictions": results,
            "warnings": warnings,
            "disclaimer": "Machine Learning Estimate – Not a Laboratory-Tested Strength Value.",
        }
    )
