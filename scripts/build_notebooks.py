#!/usr/bin/env python3
"""Write the five academic Jupyter notebooks."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    }
    (NB / name).write_text(nbf.writes(nb))


def notebook_01():
    write(
        "01_data_exploration.ipynb",
        [
            md("# Deliverable context: Exploratory Data Analysis\n\nOfficial UCI Concrete Compressive Strength dataset (Yeh, 1998). Outliers are analysed, not automatically deleted."),
            code("import sys\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\nimport pandas as pd\nimport numpy as np\nfrom src.data_loader import load_or_prepare, validate_dataset\nfrom src.preprocessing import iqr_bounds, report_duplicates\nfrom src.visualization import plot_boxplots, plot_correlation_heatmap, plot_feature_target_scatter, plot_histograms, plot_outlier_focus\n\ndf = load_or_prepare()\nreport = validate_dataset(df)\nprint(report)\ndf.head()"),
            md("## Shape, types, missing values, duplicates, descriptive statistics"),
            code("print('shape', df.shape)\nprint(df.dtypes)\nprint('missing', df.isna().sum())\nprint('duplicates', report_duplicates(df))\ndisplay(df.describe().T)\nprint('IQR-style quartiles already included above (25%, 50%, 75%).')"),
            md("## Histograms, boxplots, heatmap, scatterplots"),
            code("print(plot_histograms(df))\nprint(plot_boxplots(df))\nprint(plot_correlation_heatmap(df))\nprint(plot_feature_target_scatter(df))"),
            md("## Outlier analysis: water and superplasticizer (IQR)\n\nHigh-range water reducers and unusually wet or dry mixes appear in high-performance concrete. An IQR flag is not proof of a data error, so these rows are retained."),
            code("bounds = {'water': iqr_bounds(df['water']), 'superplasticizer': iqr_bounds(df['superplasticizer'])}\nprint(bounds)\nprint(plot_outlier_focus(df, bounds))\nprint('Rows remain:', len(df))"),
        ],
    )


def notebook_02():
    write(
        "02_gradient_descent.ipynb",
        [
            md("# Deliverable 1 — Gradient Descent Linear Regression\n\nImplemented in NumPy only (`src/gradient_descent.py`). Features are standardised before descent. Learning rates: 0.0001, 0.001, 0.01, 0.1."),
            code("import sys\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\nfrom src.data_loader import load_or_prepare\nfrom src.preprocessing import make_split\nfrom src.gradient_descent import run_learning_rate_sweep\nfrom src.evaluation import regression_metrics\nfrom src.models import linear_regression_pipeline\nfrom src.visualization import plot_cost_histories, plot_learning_rate_final_cost\n\nsplit = make_split(load_or_prepare())\ngd = run_learning_rate_sweep(split.X_train_scaled, split.y_train.values, n_iterations=4000)\nhistories = {lr: m.cost_history for lr, m in gd.items()}\nprint(plot_cost_histories(histories))\nfinal = {lr: m.cost_history[-1] if m.cost_history else None for lr, m in gd.items()}\nprint(final)\nprint(plot_learning_rate_final_cost({k: v for k, v in final.items() if v is not None}))"),
            md("## Comparison with scikit-learn Linear Regression\n\nSame scaled features and the same train/test split. Scikit-learn uses a linear least-squares solver rather than iterative gradient descent, so coefficients should be close when the learning rate converges."),
            code("best_lr = min(final, key=lambda k: final[k] if final[k] is not None else 1e18)\nmodel = gd[best_lr]\ngd_pred = model.predict(split.X_test_scaled)\nprint('GD', best_lr, regression_metrics(split.y_test, gd_pred), 'iters', model.converged_iteration)\npipe = linear_regression_pipeline()\npipe.fit(split.X_train, split.y_train)\nprint('sklearn', regression_metrics(split.y_test, pipe.predict(split.X_test)))\nprint('GD weights', model.weights, 'bias', model.bias)"),
        ],
    )


def notebook_03():
    write(
        "03_feature_engineering.ipynb",
        [
            md("# Deliverable 2 — Feature Engineering\n\n**Water–cement ratio** is a classical predictor of porosity and strength. **Age groups** capture non-linear strength gain during curing. Linear Regression evaluates Experiment A (eight original features) versus Experiment B (plus W/C and age-group dummies). Improvement is not assumed."),
            code("import sys\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\nimport pandas as pd\nfrom sklearn.linear_model import LinearRegression\nfrom src.data_loader import load_or_prepare\nfrom src.preprocessing import make_split\nfrom src.feature_engineering import add_engineered_features, experiment_b_feature_frame\nfrom src.evaluation import regression_metrics\nfrom src import TARGET_COLUMN\n\ndf = load_or_prepare()\nsplit = make_split(df)\neng = add_engineered_features(df)\nprint(eng[['water','cement','water_cement_ratio','age','age_group']].head(10))\nprint(eng['age_group'].value_counts())"),
            code("lr = LinearRegression().fit(split.X_train, split.y_train)\nmetrics_a = regression_metrics(split.y_test, lr.predict(split.X_test))\ntrain_df = split.X_train.copy(); train_df[TARGET_COLUMN] = split.y_train.values\ntest_df = split.X_test.copy(); test_df[TARGET_COLUMN] = split.y_test.values\nlr_b = LinearRegression().fit(experiment_b_feature_frame(train_df), split.y_train)\nmetrics_b = regression_metrics(split.y_test, lr_b.predict(experiment_b_feature_frame(test_df)))\nprint('Experiment A', metrics_a)\nprint('Experiment B', metrics_b)\nprint('B improved RMSE?', metrics_b['rmse'] < metrics_a['rmse'])"),
        ],
    )


def notebook_04():
    write(
        "04_model_comparison.ipynb",
        [
            md("# Deliverable 3 — Model Comparison\n\nAll metrics below are held-out test metrics produced by `train.py` from actual predictions. The best model is the lowest RMSE on that split, not a pre-chosen algorithm."),
            code("import sys\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\nimport json\nimport pandas as pd\n\ncomparison = pd.read_csv(ROOT / 'reports' / 'model_comparison.csv')\nmeta = json.loads((ROOT / 'models' / 'model_metadata.json').read_text())\ndisplay(comparison.sort_values('rmse'))\nprint('Best:', meta['best_model_name'], meta['best_model_metrics'])\nprint('Split:', meta['evaluation_split'])"),
            md("Polynomial features let linear least squares fit curved surfaces by expanding the original mix variables. Random forests average many trees. XGBoost adds trees that correct previous residuals. The neural network stacks ReLU layers (64-32-16) with a linear output.\n\nSaved plots: `outputs/visualizations/avp_*.png`, `resid_hist_*.png`, `model_performance_comparison.png`."),
        ],
    )


def notebook_05():
    write(
        "05_learning_curves.ipynb",
        [
            md("# Deliverable 4 — Learning Curve Report\n\nTraining RMSE versus cross-validation RMSE as the training sample grows. Diagnoses are heuristic readings of the **computed** curves, not slogans."),
            code("import sys\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\nimport json\nimport pandas as pd\n\nlc = pd.read_csv(ROOT / 'reports' / 'learning_curve_analysis.csv')\nmeta = json.loads((ROOT / 'models' / 'model_metadata.json').read_text())\ndisplay(lc.groupby('model').tail(1))\nprint('Diagnoses:')\nfor k, v in meta['learning_curve_diagnoses'].items():\n    print('\\n', k, '\\n', v)"),
            md("### How to read the plots\n\n- **Capacity-limited / underfitting:** train and CV errors stay high and close.\n- **Overfitting:** train error much lower than CV error.\n- **Data-limited:** CV error still falling at the largest sample size.\n\nFigures: `outputs/visualizations/lc_linear_regression.png`, `lc_polynomial_degree_2.png`, `lc_random_forest.png`, `lc_xgboost.png`, `lc_neural_network.png`."),
        ],
    )


if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()
    notebook_05()
    print("Notebooks written.")
