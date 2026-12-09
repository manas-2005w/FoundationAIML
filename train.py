#!/usr/bin/env python3
"""Train all models, write artifacts, and generate academic reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN  # noqa: E402
from src.data_loader import load_or_prepare  # noqa: E402
from src.evaluation import (  # noqa: E402
    diagnose_learning_curve,
    neural_net_learning_curve,
    regression_metrics,
    residual_analysis,
    sklearn_learning_curve_data,
)
from src.feature_engineering import add_engineered_features, experiment_b_feature_frame  # noqa: E402
from src.gradient_descent import GradientDescentLinearRegression, run_learning_rate_sweep  # noqa: E402
from src.models import (  # noqa: E402
    RF_PARAM_DISTRIBUTIONS,
    XGB_PARAM_DISTRIBUTIONS,
    build_neural_network,
    linear_regression_pipeline,
    polynomial_regression_pipeline,
    random_forest_estimator,
    xgboost_estimator,
)
from src.preprocessing import iqr_bounds, make_split  # noqa: E402
from src.visualization import (  # noqa: E402
    plot_actual_vs_predicted,
    plot_boxplots,
    plot_correlation_heatmap,
    plot_cost_histories,
    plot_feature_importance,
    plot_feature_target_scatter,
    plot_histograms,
    plot_learning_curve,
    plot_learning_rate_final_cost,
    plot_model_comparison,
    plot_nn_history,
    plot_outlier_focus,
    plot_residual_distribution,
    plot_residual_vs_predicted,
)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
VIZ_DIR = ROOT / "outputs" / "visualizations"


def _metrics_row(name: str, y_true, y_pred) -> dict:
    m = regression_metrics(y_true, y_pred)
    m["model"] = name
    return m


def feature_engineering_experiment(split) -> dict:
    lr = LinearRegression()
    lr.fit(split.X_train, split.y_train)
    pred_a = lr.predict(split.X_test)
    metrics_a = regression_metrics(split.y_test, pred_a)

    train_df = split.X_train.copy()
    train_df[TARGET_COLUMN] = split.y_train.values
    test_df = split.X_test.copy()
    test_df[TARGET_COLUMN] = split.y_test.values
    Xb_train = experiment_b_feature_frame(train_df)
    Xb_test = experiment_b_feature_frame(test_df)
    lr_b = LinearRegression()
    lr_b.fit(Xb_train, split.y_train)
    pred_b = lr_b.predict(Xb_test)
    metrics_b = regression_metrics(split.y_test, pred_b)
    return {
        "experiment_a_original_features": metrics_a,
        "experiment_b_engineered_features": metrics_b,
        "improved": metrics_b["rmse"] < metrics_a["rmse"],
    }


def write_site_engineer_brief(best_name: str, safety: dict, fe: dict, comparison: pd.DataFrame) -> None:
    err = safety["error_percentiles"]
    text = f"""# Site Engineer Brief

## Purpose

This brief translates the machine learning study of concrete compressive strength
into operational guidance for site engineers and project planners.

The target quantity is **compressive strength in megapascals (MPa)**, estimated
from mix composition and curing age. The dataset is the official UCI Concrete
Compressive Strength collection (Yeh, 1998): 1,030 laboratory observations with
eight quantitative inputs.

## What the models actually estimate

Predictions are statistical interpolations of historical laboratory results.
They are **not** a 28-day cylinder test, **not** a certified strength value, and
**not** evidence of compliance with IS 456, ACI 318, Eurocode 2, or any other
structural standard.

The best-performing model on the held-out test split (20% of the cleaned data,
`random_state=42`) is **{best_name}**.

Held-out test metrics for that model:

- RMSE: {safety['test_metrics']['rmse']:.3f} MPa
- MAE: {safety['test_metrics']['mae']:.3f} MPa
- R²: {safety['test_metrics']['r2']:.3f}

## Error profile (held-out test set, {best_name})

Absolute prediction error percentiles:

- 50th percentile (median): {err['50']:.2f} MPa
- 75th percentile: {err['75']:.2f} MPa
- 90th percentile: {err['90']:.2f} MPa
- 95th percentile: {err['95']:.2f} MPa
- 99th percentile: {err['99']:.2f} MPa
- Maximum absolute error: {safety['max_abs_error']:.2f} MPa

Direction of error:

- Overprediction rate (predicted > actual): {100 * safety['overprediction_rate']:.1f}%
- Underprediction rate (predicted < actual): {100 * safety['underprediction_rate']:.1f}%

Mean residual (predicted − actual): {safety['mean_residual']:.3f} MPa.

### Errors by curing-age group

{safety['error_by_age_group_markdown']}

## Why overprediction is dangerous

If the model **overpredicts** strength, a mix may be treated as adequate when the
hardened concrete is weaker than estimated. That can affect formwork stripping
schedules, early loading, and—if misused as a substitute for testing—structural
acceptance. Overprediction is therefore the more hazardous error direction for
safety-critical decisions.

Underprediction is conservative for strength but can still cause waste, delay,
and unnecessary mix redesign. Neither direction is a substitute for laboratory
testing when acceptance is required.

## Why a low RMSE does not establish structural safety

RMSE is an **average** of squared errors on a historical test split. It does not:

- bound the error of the next mix placed on site;
- cover mixes outside the training ranges (unusual binders, extreme ages, or
  field-cured conditions);
- include workmanship, compaction, temperature, humidity, or testing procedure;
- satisfy the sampling and testing rules of a construction specification.

A model can have a respectable R² and still produce individual errors of several
megapascals—large enough to matter near a specified characteristic strength.

## Feature-engineering note (Linear Regression study)

Experiment A used the original eight features. Experiment B added water–cement
ratio and curing-age groups.

- Experiment A RMSE: {fe['experiment_a_original_features']['rmse']:.3f} MPa
- Experiment B RMSE: {fe['experiment_b_engineered_features']['rmse']:.3f} MPa

Engineered features {'did' if fe['improved'] else 'did not'} reduce Linear
Regression test RMSE. The production comparison of non-linear models was kept on
the original eight features so rankings remain comparable.

## WHEN TO TRUST

Use the application for **preliminary estimation and planning** when:

- the mix proportions and age lie within the ranges observed in the training data;
- the result is treated as an **order-of-magnitude planning aid**, not a test result;
- a qualified engineer reviews the estimate alongside mix design practice;
- decisions are limited to scheduling, comparative mix screening, or classroom /
  research demonstration.

## WHEN TO WAIT

Wait for laboratory testing (and do not use the estimate as acceptance) when:

- structural acceptance, load-bearing decisions, or safety-critical work is involved;
- the mix is unusual (new admixtures, recycled aggregates, field-cured extremes);
- inputs fall outside the training distribution;
- contractual or code-required cylinder/cube tests are specified;
- early-age formwork removal or prestressing depends on measured strength.

## Model comparison snapshot (held-out test set)

{comparison.to_string(index=False)}

## Bottom line

Machine learning can shorten **planning** cycles by providing an early numerical
estimate. It cannot shorten the **acceptance** cycle. Until a laboratory result
is in hand, treat every prediction as an uncertified estimate.

*Not a laboratory-tested strength value. Not a structural approval.*
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "site_engineer_brief.md").write_text(text)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df_raw = load_or_prepare()
    split = make_split(df_raw, drop_duplicates=True)
    df = pd.concat(
        [
            split.X_train.assign(**{TARGET_COLUMN: split.y_train.values}),
            split.X_test.assign(**{TARGET_COLUMN: split.y_test.values}),
        ],
        ignore_index=True,
    )

    print("EDA visualizations...")
    plot_histograms(df_raw)
    plot_boxplots(df_raw)
    plot_correlation_heatmap(df_raw)
    plot_feature_target_scatter(df_raw)
    bounds = {
        "water": iqr_bounds(df_raw["water"]),
        "superplasticizer": iqr_bounds(df_raw["superplasticizer"]),
    }
    plot_outlier_focus(df_raw, bounds)

    print("Feature engineering experiment (Linear Regression)...")
    fe_result = feature_engineering_experiment(split)

    print("Gradient descent sweep...")
    gd_models = run_learning_rate_sweep(
        split.X_train_scaled, split.y_train.values, n_iterations=4000
    )
    histories = {lr: m.cost_history for lr, m in gd_models.items()}
    plot_cost_histories(histories)
    final_costs = {
        lr: (m.cost_history[-1] if m.cost_history else float("inf"))
        for lr, m in gd_models.items()
    }
    plot_learning_rate_final_cost(final_costs)
    best_lr = min(final_costs, key=lambda k: final_costs[k] if np.isfinite(final_costs[k]) else 1e18)
    gd_best = gd_models[best_lr]
    gd_pred = gd_best.predict(split.X_test_scaled)

    sklearn_pipe = linear_regression_pipeline()
    sklearn_pipe.fit(split.X_train, split.y_train)
    sk_pred = sklearn_pipe.predict(split.X_test)

    print("Polynomial regression...")
    poly2 = polynomial_regression_pipeline(2)
    poly3 = polynomial_regression_pipeline(3)
    poly2.fit(split.X_train, split.y_train)
    poly3.fit(split.X_train, split.y_train)

    print("Random Forest (RandomizedSearchCV)...")
    rf_search = RandomizedSearchCV(
        random_forest_estimator(),
        RF_PARAM_DISTRIBUTIONS,
        n_iter=12,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_search.fit(split.X_train, split.y_train)
    rf_model = rf_search.best_estimator_

    print("XGBoost (RandomizedSearchCV)...")
    xgb_search = RandomizedSearchCV(
        xgboost_estimator(),
        XGB_PARAM_DISTRIBUTIONS,
        n_iter=12,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_search.fit(split.X_train, split.y_train)
    xgb_model = xgb_search.best_estimator_

    print("Neural network...")
    nn_scaler = StandardScaler()
    Xtr_nn = nn_scaler.fit_transform(split.X_train)
    Xte_nn = nn_scaler.transform(split.X_test)
    nn = build_neural_network(len(FEATURE_COLUMNS))
    es = EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)
    history = nn.fit(
        Xtr_nn,
        split.y_train.values,
        validation_split=0.15,
        epochs=250,
        batch_size=32,
        verbose=0,
        callbacks=[es],
    )
    plot_nn_history(history)
    nn_pred = nn.predict(Xte_nn, verbose=0).reshape(-1)

    predictions = {
        "gradient_descent": gd_pred,
        "linear_regression": sk_pred,
        "polynomial_degree_2": poly2.predict(split.X_test),
        "polynomial_degree_3": poly3.predict(split.X_test),
        "random_forest": rf_model.predict(split.X_test),
        "xgboost": xgb_model.predict(split.X_test),
        "neural_network": nn_pred,
    }
    display_names = {
        "gradient_descent": "Gradient Descent Linear Regression",
        "linear_regression": "Scikit-learn Linear Regression",
        "polynomial_degree_2": "Polynomial Regression (degree 2)",
        "polynomial_degree_3": "Polynomial Regression (degree 3)",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "neural_network": "Neural Network",
    }

    rows = []
    for key, pred in predictions.items():
        row = _metrics_row(key, split.y_test, pred)
        row["display_name"] = display_names[key]
        rows.append(row)
    comparison = pd.DataFrame(rows).sort_values("rmse")
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(comparison.assign(model=comparison["display_name"]))

    best_key = comparison.iloc[0]["model"]
    best_pred = np.asarray(predictions[best_key]).reshape(-1)
    y_test = split.y_test.values

    for key, pred in predictions.items():
        plot_actual_vs_predicted(
            y_test, pred, f"Actual vs predicted — {display_names[key]}", f"avp_{key}.png"
        )
        resid = np.asarray(pred).reshape(-1) - y_test
        plot_residual_distribution(resid, f"Residuals — {display_names[key]}", f"resid_hist_{key}.png")
        plot_residual_vs_predicted(
            pred, resid, f"Residual vs predicted — {display_names[key]}", f"resid_vs_pred_{key}.png"
        )

    plot_feature_importance(
        FEATURE_COLUMNS, rf_model.feature_importances_.tolist(), "rf_feature_importance.png"
    )
    plot_feature_importance(
        FEATURE_COLUMNS, xgb_model.feature_importances_.tolist(), "xgb_feature_importance.png"
    )

    print("Learning curves...")
    lc_rows = []
    lc_store = {}
    lc_specs = [
        ("linear_regression", linear_regression_pipeline()),
        ("polynomial_degree_2", polynomial_regression_pipeline(2)),
        ("random_forest", rf_model),
        ("xgboost", xgb_model),
    ]
    X_all = pd.concat([split.X_train, split.X_test], ignore_index=True)
    y_all = pd.concat([split.y_train, split.y_test], ignore_index=True)
    for key, est in lc_specs:
        data = sklearn_learning_curve_data(est, X_all, y_all, cv=5)
        diagnosis = diagnose_learning_curve(data["train_rmse"], data["cv_rmse"])
        plot_learning_curve(data, f"Learning curve — {display_names[key]}", f"lc_{key}.png")
        lc_store[key] = {**data, "diagnosis": diagnosis}
        for size, tr, cv in zip(data["train_sizes"], data["train_rmse"], data["cv_rmse"]):
            lc_rows.append(
                {"model": key, "train_size": size, "train_rmse": tr, "cv_rmse": cv, "diagnosis": diagnosis}
            )

    nn_lc = neural_net_learning_curve(build_neural_network, X_all.values, y_all.values)
    nn_diag = diagnose_learning_curve(nn_lc["train_rmse"], nn_lc["cv_rmse"])
    plot_learning_curve(nn_lc, "Learning curve — Neural Network", "lc_neural_network.png")
    lc_store["neural_network"] = {**nn_lc, "diagnosis": nn_diag}
    for size, tr, cv in zip(nn_lc["train_sizes"], nn_lc["train_rmse"], nn_lc["cv_rmse"]):
        lc_rows.append(
            {
                "model": "neural_network",
                "train_size": size,
                "train_rmse": tr,
                "cv_rmse": cv,
                "diagnosis": nn_diag,
            }
        )
    pd.DataFrame(lc_rows).to_csv(REPORTS_DIR / "learning_curve_analysis.csv", index=False)

    safety = residual_analysis(y_test, best_pred)
    safety["test_metrics"] = regression_metrics(y_test, best_pred)
    age_groups = add_engineered_features(split.X_test.assign(**{TARGET_COLUMN: y_test}))
    age_groups["abs_error"] = np.abs(best_pred - y_test)
    by_age = (
        age_groups.groupby("age_group")["abs_error"]
        .agg(["count", "mean", "median", "max"])
        .reset_index()
    )
    safety["error_by_age_group"] = by_age.to_dict(orient="records")
    md_lines = ["| Age group | N | Mean |abs error| (MPa) | Median | Max |", "|---|---:|---:|---:|---:|"]
    # Fix markdown - don't break abs
    md_lines = [
        "| Age group | N | Mean abs error (MPa) | Median | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for rec in safety["error_by_age_group"]:
        md_lines.append(
            f"| {rec['age_group']} | {int(rec['count'])} | {rec['mean']:.2f} | {rec['median']:.2f} | {rec['max']:.2f} |"
        )
    safety["error_by_age_group_markdown"] = "\n".join(md_lines)
    write_site_engineer_brief(display_names[best_key], safety, fe_result, comparison)

    joblib.dump(sklearn_pipe, MODELS_DIR / "linear_regression.pkl")
    joblib.dump(
        {
            "weights": gd_best.weights,
            "bias": gd_best.bias,
            "learning_rate": best_lr,
            "scaler": split.scaler,
        },
        MODELS_DIR / "linear_regression_gd.pkl",
    )
    joblib.dump(poly2, MODELS_DIR / "polynomial_regression.pkl")
    joblib.dump(poly3, MODELS_DIR / "polynomial_regression_degree3.pkl")
    joblib.dump(rf_model, MODELS_DIR / "random_forest.pkl")
    joblib.dump(xgb_model, MODELS_DIR / "xgboost_model.pkl")
    joblib.dump(nn_scaler, MODELS_DIR / "nn_scaler.pkl")
    nn.save(MODELS_DIR / "neural_network.keras")
    joblib.dump(split.scaler, MODELS_DIR / "preprocessor.pkl")

    strength = df_raw[TARGET_COLUMN]
    hist_counts, hist_edges = np.histogram(strength, bins=20)
    corr = df_raw[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()

    metadata = {
        "feature_order": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "evaluation_split": "held-out test set (20%), random_state=42, after dropping exact duplicate rows",
        "n_rows_raw": int(split.n_rows_raw),
        "n_rows_after_dedup": int(split.n_rows_after_dedup),
        "duplicate_count": int(split.duplicate_count),
        "n_features": len(FEATURE_COLUMNS),
        "best_model_key": best_key,
        "best_model_name": display_names[best_key],
        "best_model_metrics": comparison.iloc[0][["rmse", "mae", "r2"]].to_dict(),
        "models": {
            row["model"]: {
                "display_name": row["display_name"],
                "rmse": float(row["rmse"]),
                "mae": float(row["mae"]),
                "r2": float(row["r2"]),
            }
            for _, row in comparison.iterrows()
        },
        "feature_engineering_experiment": fe_result,
        "gradient_descent": {
            "learning_rates": {str(k): float(v) if np.isfinite(v) else None for k, v in final_costs.items()},
            "selected_learning_rate": best_lr,
            "converged_iteration": gd_best.converged_iteration,
        },
        "random_forest_best_params": rf_search.best_params_,
        "xgboost_best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in xgb_search.best_params_.items()},
        "rf_feature_importance": dict(zip(FEATURE_COLUMNS, [float(x) for x in rf_model.feature_importances_])),
        "xgb_feature_importance": dict(zip(FEATURE_COLUMNS, [float(x) for x in xgb_model.feature_importances_])),
        "iqr_outliers": bounds,
        "descriptive_stats": json.loads(df_raw.describe().to_json()),
        "strength_histogram": {
            "counts": hist_counts.astype(int).tolist(),
            "edges": hist_edges.astype(float).tolist(),
        },
        "correlation": json.loads(corr.to_json()),
        "feature_ranges": {
            col: {"min": float(df_raw[col].min()), "max": float(df_raw[col].max()), "mean": float(df_raw[col].mean())}
            for col in FEATURE_COLUMNS
        },
        "test_preview": {
            "y_true": y_test.tolist(),
            "y_pred_best": best_pred.tolist(),
            "residuals_best": (best_pred - y_test).tolist(),
        },
        "learning_curve_diagnoses": {k: v["diagnosis"] for k, v in lc_store.items()},
        "safety": {
            "overprediction_rate": safety["overprediction_rate"],
            "underprediction_rate": safety["underprediction_rate"],
            "error_percentiles": safety["error_percentiles"],
            "mean_residual": safety["mean_residual"],
            "error_by_age_group": safety["error_by_age_group"],
        },
        "disclaimer": "Machine Learning Estimate – Not a Laboratory-Tested Strength Value.",
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete.")
    print(comparison.to_string(index=False))
    print(f"Best model: {display_names[best_key]}")


if __name__ == "__main__":
    main()
