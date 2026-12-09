"""Request validation for prediction APIs."""

from __future__ import annotations

from typing import Any

FEATURE_KEYS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]

ALLOWED_MODELS = {
    "linear_regression",
    "gradient_descent",
    "polynomial_degree_2",
    "polynomial_degree_3",
    "polynomial_regression",
    "random_forest",
    "xgboost",
    "neural_network",
}

# Broad physical bounds; training-range checks are warnings, not hard rejects.
HARD_BOUNDS = {
    "cement": (1.0, 800.0),
    "slag": (0.0, 500.0),
    "fly_ash": (0.0, 400.0),
    "water": (50.0, 400.0),
    "superplasticizer": (0.0, 50.0),
    "coarse_aggregate": (400.0, 1600.0),
    "fine_aggregate": (300.0, 1400.0),
    "age": (1.0, 400.0),
}


class ValidationError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _as_float(name: str, value: Any) -> float:
    if value is None or value == "":
        raise ValidationError(f"Missing required field: {name}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{name}' must be numeric.") from exc
    if not (number == number):  # NaN
        raise ValidationError(f"Field '{name}' cannot be NaN.")
    return number


def validate_mix_payload(payload: Any, require_model: bool = False) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError("JSON body must be an object.")
    mix: dict[str, float] = {}
    missing = [k for k in FEATURE_KEYS if k not in payload]
    if missing:
        raise ValidationError(f"Missing required fields: {', '.join(missing)}")
    for key in FEATURE_KEYS:
        mix[key] = _as_float(key, payload[key])
        lo, hi = HARD_BOUNDS[key]
        if mix[key] < lo or mix[key] > hi:
            raise ValidationError(
                f"Field '{key}'={mix[key]} is outside accepted bounds [{lo}, {hi}]."
            )
    model_key = payload.get("model", "random_forest")
    if require_model and "model" not in payload:
        raise ValidationError("Missing required field: model")
    if not isinstance(model_key, str) or model_key not in ALLOWED_MODELS:
        raise ValidationError(
            f"Unknown model '{model_key}'. Allowed: {sorted(ALLOWED_MODELS)}"
        )
    mix["model"] = model_key
    return mix


def out_of_range_warnings(mix: dict, feature_ranges: dict) -> list[str]:
    warnings: list[str] = []
    for key in FEATURE_KEYS:
        rng = feature_ranges.get(key)
        if not rng:
            continue
        value = mix[key]
        if value < rng["min"] or value > rng["max"]:
            warnings.append(
                f"{key}={value} is outside the training range "
                f"[{rng['min']:.2f}, {rng['max']:.2f}]."
            )
    return warnings
