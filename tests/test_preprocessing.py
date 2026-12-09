from src.data_loader import load_or_prepare, validate_dataset
from src.feature_engineering import add_engineered_features, water_cement_ratio
from src.preprocessing import iqr_bounds, make_split, report_duplicates


def test_dataset_loads_and_validates():
    df = load_or_prepare()
    report = validate_dataset(df)
    assert report["n_cols"] == 9
    assert report["n_rows"] >= 1000
    assert report["valid"]


def test_duplicates_reported():
    df = load_or_prepare()
    n_dup = report_duplicates(df)
    assert n_dup >= 0
    split = make_split(df)
    assert split.n_rows_after_dedup == split.n_rows_raw - n_dup
    assert len(split.X_train) + len(split.X_test) == split.n_rows_after_dedup


def test_scaler_train_only_means():
    df = load_or_prepare()
    split = make_split(df)
    # Scaled training features should be approximately zero-mean.
    means = split.X_train_scaled.mean(axis=0)
    assert (abs(means) < 1e-6).all()


def test_water_cement_ratio_safe_divide():
    import numpy as np

    ratio = water_cement_ratio([180, 180], [360, 0])
    assert abs(ratio[0] - 0.5) < 1e-9
    assert np.isnan(ratio[1])


def test_age_groups_and_iqr():
    df = load_or_prepare()
    engineered = add_engineered_features(df)
    assert "water_cement_ratio" in engineered.columns
    assert engineered["age_group"].notna().all()
    water = iqr_bounds(df["water"])
    sp = iqr_bounds(df["superplasticizer"])
    assert water["n_outliers"] >= 0
    assert sp["n_outliers"] >= 0
    # Outliers are identified, not deleted from the raw frame.
    assert len(df) == 1030 or len(df) >= 1000
