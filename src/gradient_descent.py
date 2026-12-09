"""Linear regression trained with batch gradient descent implemented in NumPy only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GradientDescentLinearRegression:
    learning_rate: float = 0.01
    n_iterations: int = 5000
    tol: float = 1e-8
    cost_history: list[float] = field(default_factory=list)
    weights: np.ndarray | None = None
    bias: float = 0.0
    converged_iteration: int | None = None

    def hypothesis(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

    def compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        n = X.shape[0]
        residuals = self.hypothesis(X) - y
        return float((residuals @ residuals) / (2 * n))

    def _gradients(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        n = X.shape[0]
        residuals = self.hypothesis(X) - y
        dw = (X.T @ residuals) / n
        db = float(np.sum(residuals) / n)
        return dw, db

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientDescentLinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n_features = X.shape[1]
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.cost_history = []
        self.converged_iteration = None

        previous_cost = None
        for i in range(self.n_iterations):
            dw, db = self._gradients(X, y)
            self.weights = self.weights - self.learning_rate * dw
            self.bias = self.bias - self.learning_rate * db
            cost = self.compute_cost(X, y)
            if not np.isfinite(cost):
                break
            self.cost_history.append(cost)
            if previous_cost is not None and abs(previous_cost - cost) < self.tol:
                self.converged_iteration = i + 1
                break
            previous_cost = cost
        if self.converged_iteration is None:
            self.converged_iteration = len(self.cost_history)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model has not been fitted.")
        return self.hypothesis(np.asarray(X, dtype=float))


def run_learning_rate_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    learning_rates: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1),
    n_iterations: int = 5000,
) -> dict[float, GradientDescentLinearRegression]:
    results: dict[float, GradientDescentLinearRegression] = {}
    for lr in learning_rates:
        model = GradientDescentLinearRegression(learning_rate=lr, n_iterations=n_iterations)
        model.fit(X_train, y_train)
        results[lr] = model
    return results
