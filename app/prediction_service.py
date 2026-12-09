"""Load saved models and run inference with training-time transforms."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.validators import FEATURE_KEYS, ValidationError
from src.feature_engineering import water_cement_ratio
from src.gradient_descent import GradientDescentLinearRegression


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.models_dir = self.root / "models"
        self.loaded: dict = {}
        self.errors: dict[str, str] = {}
        self.metadata: dict = {}
        self._load()

    def _load(self) -> None:
        meta_path = self.models_dir / "model_metadata.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text())
        else:
            self.errors["metadata"] = "model_metadata.json is missing. Run train.py first."

        loaders = {
            "linear_regression": lambda: joblib.load(self.models_dir / "linear_regression.pkl"),
            "polynomial_degree_2": lambda: joblib.load(self.models_dir / "polynomial_regression.pkl"),
            "polynomial_degree_3": lambda: joblib.load(self.models_dir / "polynomial_regression_degree3.pkl"),
            "random_forest": lambda: joblib.load(self.models_dir / "random_forest.pkl"),
            "xgboost": lambda: joblib.load(self.models_dir / "xgboost_model.pkl"),
            "gradient_descent": self._load_gd,
            "neural_network": self._load_nn,
        }
        for key, loader in loaders.items():
            try:
                self.loaded[key] = loader()
            except Exception as exc:  # noqa: BLE001
                self.errors[key] = str(exc)

    def _load_gd(self):
        blob = joblib.load(self.models_dir / "linear_regression_gd.pkl")
        model = GradientDescentLinearRegression()
        model.weights = np.asarray(blob["weights"])
        model.bias = float(blob["bias"])
        return {"model": model, "scaler": blob["scaler"]}

    def _load_nn(self):
        from tensorflow import keras

        model = keras.models.load_model(self.models_dir / "neural_network.keras")
        scaler = joblib.load(self.models_dir / "nn_scaler.pkl")
        return {"model": model, "scaler": scaler}

    def available_models(self) -> list[str]:
        return sorted(self.loaded.keys())

    def health(self) -> dict:
        return {
            "status": "ok" if self.loaded and "metadata" not in self.errors else "degraded",
            "models_loaded": self.available_models(),
            "load_errors": self.errors,
        }

    def _frame(self, mix: dict) -> pd.DataFrame:
        return pd.DataFrame([{k: mix[k] for k in FEATURE_KEYS}])[FEATURE_KEYS]

    def predict_one(self, mix: dict, model_key: str) -> dict:
        alias = {
            "polynomial_regression": "polynomial_degree_2",
        }
        model_key = alias.get(model_key, model_key)
        if model_key not in self.loaded:
            raise ValidationError(
                f"Model '{model_key}' is not loaded: {self.errors.get(model_key, 'unknown error')}",
                status=503,
            )
        X = self._frame(mix)
        artifact = self.loaded[model_key]
        if model_key == "gradient_descent":
            Xs = artifact["scaler"].transform(X)
            pred = float(artifact["model"].predict(Xs)[0])
        elif model_key == "neural_network":
            Xs = artifact["scaler"].transform(X)
            pred = float(artifact["model"].predict(Xs, verbose=0).reshape(-1)[0])
        else:
            pred = float(np.asarray(artifact.predict(X)).reshape(-1)[0])

        wc = float(water_cement_ratio([mix["water"]], [mix["cement"]])[0])
        metrics = (self.metadata.get("models") or {}).get(model_key, {})
        display = metrics.get("display_name", model_key)
        return {
            "predicted_strength_mpa": pred,
            "model": model_key,
            "model_display_name": display,
            "water_cement_ratio": None if np.isnan(wc) else wc,
            "age_days": mix["age"],
            "inputs": {k: mix[k] for k in FEATURE_KEYS},
            "test_metrics": {
                "rmse": metrics.get("rmse"),
                "mae": metrics.get("mae"),
                "r2": metrics.get("r2"),
                "evaluation_split": self.metadata.get("evaluation_split"),
            },
            "disclaimer": "Machine Learning Estimate – Not a Laboratory-Tested Strength Value.",
        }

    def predict_all(self, mix: dict) -> list[dict]:
        results = []
        for key in self.available_models():
            results.append(self.predict_one(mix, key))
        return results

    def dashboard_payload(self) -> dict:
        if not self.metadata:
            raise ValidationError("Metadata not loaded. Train models first (python train.py).", 503)
        csv_path = self.root / "data" / "processed" / "concrete.csv"
        n_records = self.metadata.get("n_rows_raw")
        if csv_path.exists():
            n_records = int(len(pd.read_csv(csv_path)))
        return {
            "n_records": n_records,
            "n_features": self.metadata.get("n_features"),
            "best_model": self.metadata.get("best_model_name"),
            "best_model_key": self.metadata.get("best_model_key"),
            "best_rmse": (self.metadata.get("best_model_metrics") or {}).get("rmse"),
            "best_r2": (self.metadata.get("best_model_metrics") or {}).get("r2"),
            "models": self.metadata.get("models"),
            "strength_histogram": self.metadata.get("strength_histogram"),
            "correlation": self.metadata.get("correlation"),
            "rf_feature_importance": self.metadata.get("rf_feature_importance"),
            "xgb_feature_importance": self.metadata.get("xgb_feature_importance"),
            "descriptive_stats": self.metadata.get("descriptive_stats"),
            "test_preview": self.metadata.get("test_preview"),
            "evaluation_split": self.metadata.get("evaluation_split"),
            "feature_ranges": self.metadata.get("feature_ranges"),
            "safety": self.metadata.get("safety"),
            "learning_curve_diagnoses": self.metadata.get("learning_curve_diagnoses"),
        }
