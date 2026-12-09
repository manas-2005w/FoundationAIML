"""Engineered features: water-cement ratio and curing-age groups."""

from __future__ import annotations

import numpy as np
import pandas as pd

AGE_GROUP_LABELS = (
    "Early Curing",
    "Standard Curing",
    "Extended Curing",
    "Long-Term Curing",
)


def water_cement_ratio(water: pd.Series | np.ndarray, cement: pd.Series | np.ndarray) -> np.ndarray:
    """Water / Cement with a safe denominator for zero cement values."""
    water_arr = np.asarray(water, dtype=float)
    cement_arr = np.asarray(cement, dtype=float)
    return water_arr / np.where(np.abs(cement_arr) < 1e-12, np.nan, cement_arr)


def age_group(age: pd.Series | np.ndarray) -> pd.Series:
    """
    1–7 days: Early Curing
    8–28 days: Standard Curing
    29–90 days: Extended Curing
    Above 90 days: Long-Term Curing
    """
    age_arr = np.asarray(age, dtype=float)
    bins = [0, 7, 28, 90, np.inf]
    labels = list(AGE_GROUP_LABELS)
    return pd.cut(age_arr, bins=bins, labels=labels, right=True)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["water_cement_ratio"] = water_cement_ratio(out["water"], out["cement"])
    out["age_group"] = age_group(out["age"]).astype(str)
    dummies = pd.get_dummies(out["age_group"], prefix="age_group")
    expected = [f"age_group_{label}" for label in AGE_GROUP_LABELS]
    for col in expected:
        if col not in dummies.columns:
            dummies[col] = 0
    out = pd.concat([out, dummies[expected]], axis=1)
    return out


def experiment_b_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Original eight features plus water-cement ratio and age-group dummies."""
    from src import FEATURE_COLUMNS

    engineered = add_engineered_features(df)
    dummy_cols = [f"age_group_{label}" for label in AGE_GROUP_LABELS]
    cols = FEATURE_COLUMNS + ["water_cement_ratio"] + dummy_cols
    return engineered[cols].fillna(0)
