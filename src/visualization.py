"""Matplotlib / Seaborn figures saved under outputs/visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import FEATURE_COLUMNS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIZ_DIR = PROJECT_ROOT / "outputs" / "visualizations"


def _save(fig: plt.Figure, name: str) -> str:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    path = VIZ_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_histograms(df: pd.DataFrame) -> str:
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(df[col], ax=ax, kde=True, color="#1f4e79")
        ax.set_title(col.replace("_", " ").title())
    return _save(fig, "histograms.png")


def plot_boxplots(df: pd.DataFrame) -> str:
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax, col in zip(axes.ravel(), cols):
        sns.boxplot(x=df[col], ax=ax, color="#4c78a8")
        ax.set_title(col.replace("_", " ").title())
    return _save(fig, "boxplots.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="vlag", ax=ax, center=0)
    ax.set_title("Feature correlation heatmap")
    return _save(fig, "correlation_heatmap.png")


def plot_feature_target_scatter(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), FEATURE_COLUMNS):
        ax.scatter(df[col], df[TARGET_COLUMN], alpha=0.35, s=12, color="#1f4e79")
        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("Strength (MPa)")
    fig.suptitle("Feature versus compressive strength")
    return _save(fig, "feature_target_scatter.png")


def plot_outlier_focus(df: pd.DataFrame, bounds: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ("water", "superplasticizer")):
        sns.boxplot(x=df[col], ax=ax, color="#f4a261")
        b = bounds[col]
        ax.axvline(b["lower"], color="red", linestyle="--", label="IQR fence")
        ax.axvline(b["upper"], color="red", linestyle="--")
        ax.set_title(f"{col} (outliers={b['n_outliers']})")
        ax.legend()
    return _save(fig, "water_superplasticizer_outliers.png")


def plot_cost_histories(histories: dict[float, list[float]]) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    for lr, hist in histories.items():
        ax.plot(hist, label=f"lr={lr}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE / 2")
    ax.set_title("Gradient descent cost versus iteration")
    ax.legend()
    ax.set_yscale("log")
    return _save(fig, "gd_cost_vs_iteration.png")


def plot_learning_rate_final_cost(final_costs: dict[float, float]) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    lrs = [str(k) for k in final_costs]
    ax.bar(lrs, list(final_costs.values()), color="#1f4e79")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Final cost")
    ax.set_title("Learning-rate comparison")
    return _save(fig, "gd_learning_rate_comparison.png")


def plot_actual_vs_predicted(y_true, y_pred, title: str, filename: str) -> str:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.45, s=18, color="#1f4e79")
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color="#c1121f", linewidth=1.5)
    ax.set_xlabel("Actual strength (MPa)")
    ax.set_ylabel("Predicted strength (MPa)")
    ax.set_title(title)
    return _save(fig, filename)


def plot_residual_distribution(residuals, title: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(residuals, kde=True, ax=ax, color="#2a9d8f")
    ax.axvline(0, color="#c1121f")
    ax.set_title(title)
    ax.set_xlabel("Residual (predicted − actual) MPa")
    return _save(fig, filename)


def plot_residual_vs_predicted(y_pred, residuals, title: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_pred, residuals, alpha=0.4, s=16, color="#1f4e79")
    ax.axhline(0, color="#c1121f")
    ax.set_xlabel("Predicted strength (MPa)")
    ax.set_ylabel("Residual (MPa)")
    ax.set_title(title)
    return _save(fig, filename)


def plot_model_comparison(table: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ("rmse", "mae", "r2")):
        sns.barplot(data=table, x="model", y=metric, ax=ax, color="#1f4e79")
        ax.tick_params(axis="x", rotation=35)
        ax.set_title(metric.upper())
    return _save(fig, "model_performance_comparison.png")


def plot_feature_importance(names: list[str], importances: list[float], filename: str) -> str:
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([names[i] for i in order], [importances[i] for i in order], color="#1f4e79")
    ax.set_xlabel("Importance")
    ax.set_title("Feature importance")
    return _save(fig, filename)


def plot_learning_curve(data: dict, title: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(data["train_sizes"], data["train_rmse"], marker="o", label="Training RMSE")
    ax.plot(data["train_sizes"], data["cv_rmse"], marker="o", label="Cross-validation RMSE")
    ax.set_xlabel("Training sample size")
    ax.set_ylabel("RMSE (MPa)")
    ax.set_title(title)
    ax.legend()
    return _save(fig, filename)


def plot_nn_history(history) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["loss"], label="Training loss")
    ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title("Neural network training and validation loss")
    ax.legend()
    return _save(fig, "nn_training_validation_loss.png")
