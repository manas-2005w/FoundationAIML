from pathlib import Path

import joblib
import numpy as np
import pytest

from src import FEATURE_COLUMNS
from src.gradient_descent import GradientDescentLinearRegression

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@pytest.fixture(scope="module")
def sample_X():
    return np.array([[540, 0, 0, 162, 2.5, 1040, 676, 28]], dtype=float)


def test_gradient_descent_fits_toy_line():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    true_w = np.array([1.5, -2.0, 0.5])
    y = X @ true_w + 4.0
    model = GradientDescentLinearRegression(learning_rate=0.1, n_iterations=2000)
    model.fit(X, y)
    pred = model.predict(X)
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert rmse < 0.05


@pytest.mark.skipif(not (MODELS / "random_forest.pkl").exists(), reason="Train models first")
def test_saved_models_predict_shape(sample_X):
    import pandas as pd

    X = pd.DataFrame(sample_X, columns=FEATURE_COLUMNS)
    rf = joblib.load(MODELS / "random_forest.pkl")
    pred = rf.predict(X)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0])

    lr = joblib.load(MODELS / "linear_regression.pkl")
    assert np.isfinite(lr.predict(X)[0])
