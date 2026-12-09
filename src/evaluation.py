"""Metrics, residual diagnostics, and learning-curve helpers."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

from src import RANDOM_STATE


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def residual_analysis(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    residuals = y_pred - y_true
    abs_err = np.abs(residuals)
    return {
        "residuals": residuals.tolist(),
        "absolute_errors": abs_err.tolist(),
        "mean_residual": float(np.mean(residuals)),
        "std_residual": float(np.std(residuals)),
        "overprediction_rate": float(np.mean(residuals > 0)),
        "underprediction_rate": float(np.mean(residuals < 0)),
        "error_percentiles": {
            str(p): float(np.percentile(abs_err, p)) for p in (50, 75, 90, 95, 99)
        },
        "max_abs_error": float(np.max(abs_err)),
        "mean_abs_error": float(np.mean(abs_err)),
    }


def sklearn_learning_curve_data(estimator, X, y, cv: int = 5) -> dict:
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.1, 1.0, 8),
        n_jobs=-1,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    train_rmse = -np.mean(train_scores, axis=1)
    val_rmse = -np.mean(val_scores, axis=1)
    return {
        "train_sizes": train_sizes.tolist(),
        "train_rmse": train_rmse.tolist(),
        "cv_rmse": val_rmse.tolist(),
        "gap": (val_rmse - train_rmse).tolist(),
    }


def diagnose_learning_curve(train_rmse: list[float], cv_rmse: list[float]) -> str:
    """Heuristic diagnosis based on the final points of the curve."""
    tr = train_rmse[-1]
    cv = cv_rmse[-1]
    gap = cv - tr
    if tr > 8 and cv > 8 and gap < 2:
        return (
            "Capacity-limited / underfitting: both training and CV error remain high "
            "and similar. Additional data is unlikely to help as much as a more flexible model."
        )
    if gap > 3 and tr < 4:
        return (
            "Overfitting: training error is low while CV error stays higher. "
            "Regularization, shallower trees, or more data may help."
        )
    if gap > 1.5 and abs(cv_rmse[-1] - cv_rmse[max(0, len(cv_rmse) - 3)]) > 0.4:
        return (
            "Data-limited: CV error is still declining as sample size grows. "
            "More labelled mixes would likely improve generalization."
        )
    if gap <= 1.5 and tr < 6:
        return (
            "Well-behaved fit: training and CV errors are reasonably close. "
            "Further gains may be modest without richer features or more data."
        )
    return (
        "Mixed pattern: inspect the plotted curves. The model may be partially "
        "capacity-limited with a remaining generalization gap."
    )


def neural_net_learning_curve(
    builder: Callable[[int], object],
    X: np.ndarray,
    y: np.ndarray,
    train_fracs: tuple[float, ...] = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0),
) -> dict:
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    sizes, train_rmse, val_rmse = [], [], []
    n = len(X_tr)
    for frac in train_fracs:
        k = max(32, int(n * frac))
        xb, yb = X_tr[:k], y_tr[:k]
        model = builder(X.shape[1])
        es = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
        model.fit(
            xb,
            yb,
            validation_data=(X_val, y_val),
            epochs=200,
            batch_size=32,
            verbose=0,
            callbacks=[es],
        )
        pred_tr = model.predict(xb, verbose=0).reshape(-1)
        pred_val = model.predict(X_val, verbose=0).reshape(-1)
        sizes.append(k)
        train_rmse.append(float(np.sqrt(mean_squared_error(yb, pred_tr))))
        val_rmse.append(float(np.sqrt(mean_squared_error(y_val, pred_val))))
    return {
        "train_sizes": sizes,
        "train_rmse": train_rmse,
        "cv_rmse": val_rmse,
        "gap": [v - t for v, t in zip(val_rmse, train_rmse)],
    }
