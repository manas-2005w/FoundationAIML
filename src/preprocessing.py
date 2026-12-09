"""Train/test splitting, scaling, and duplicate reporting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: StandardScaler
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    duplicate_count: int
    n_rows_raw: int
    n_rows_after_dedup: int


def report_duplicates(df: pd.DataFrame) -> int:
    return int(df.duplicated().sum())


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows after counting them. Raw copy is preserved separately."""
    n_dup = report_duplicates(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    return cleaned, n_dup


def iqr_outlier_mask(series: pd.Series) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def iqr_bounds(series: pd.Series) -> dict:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower": float(q1 - 1.5 * iqr),
        "upper": float(q3 + 1.5 * iqr),
        "min": float(series.min()),
        "max": float(series.max()),
        "n_outliers": int(iqr_outlier_mask(series).sum()),
    }


def make_split(df: pd.DataFrame, drop_duplicates: bool = True) -> SplitData:
    n_raw = len(df)
    if drop_duplicates:
        working, n_dup = drop_exact_duplicates(df)
    else:
        working, n_dup = df.copy(), report_duplicates(df)

    X = working[FEATURE_COLUMNS]
    y = working[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        scaler=scaler,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        duplicate_count=n_dup,
        n_rows_raw=n_raw,
        n_rows_after_dedup=len(working),
    )
