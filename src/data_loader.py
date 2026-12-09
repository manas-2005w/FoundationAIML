"""Load and validate the official UCI Concrete Compressive Strength dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import COLUMN_RENAME_MAP, FEATURE_COLUMNS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_XLS = PROJECT_ROOT / "data" / "raw" / "Concrete_Data.xls"
RAW_XLS_FALLBACK = PROJECT_ROOT / "Concrete_Data.xls"
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "concrete.csv"


def _normalize_columns(columns: list[str]) -> dict[str, str]:
    """Map verbose UCI headers (and slight spacing variants) to short names."""
    mapping: dict[str, str] = {}
    for col in columns:
        compact = " ".join(str(col).split())
        matched = None
        for original, short in COLUMN_RENAME_MAP.items():
            if " ".join(original.split()) == compact:
                matched = short
                break
        if matched is None:
            lower = compact.lower()
            if "cement" in lower and "water" not in lower and "ratio" not in lower:
                matched = "cement"
            elif "slag" in lower:
                matched = "slag"
            elif "fly" in lower:
                matched = "fly_ash"
            elif lower.startswith("water") or "water" in lower and "cement" not in lower:
                matched = "water"
            elif "superplasticizer" in lower:
                matched = "superplasticizer"
            elif "coarse" in lower:
                matched = "coarse_aggregate"
            elif "fine" in lower:
                matched = "fine_aggregate"
            elif "age" in lower:
                matched = "age"
            elif "compressive" in lower or "strength" in lower:
                matched = "strength"
        if matched is None:
            raise ValueError(f"Unrecognized column: {col!r}")
        mapping[col] = matched
    return mapping


def load_raw_dataframe(path: Path | None = None) -> pd.DataFrame:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend([PROCESSED_CSV, RAW_XLS, RAW_XLS_FALLBACK])

    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            if candidate.suffix.lower() in {".xls", ".xlsx"}:
                df = pd.read_excel(candidate)
            else:
                df = pd.read_csv(candidate)
            if set(FEATURE_COLUMNS + [TARGET_COLUMN]).issubset(df.columns):
                return df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
            mapping = _normalize_columns(list(df.columns))
            df = df.rename(columns=mapping)
            missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
            if missing:
                raise ValueError(f"{candidate} is missing columns: {missing}")
            return df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
        except Exception as exc:  # noqa: BLE001 — try next candidate
            last_error = exc
            continue

    raise FileNotFoundError(
        "Could not load the UCI Concrete dataset. Place Concrete_Data.xls in "
        f"data/raw/ or the project root. Last error: {last_error}"
    )


def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate shape and types. Official UCI file has 1030 rows and 9 columns."""
    issues: list[str] = []
    n_rows, n_cols = df.shape
    if n_cols != 9:
        issues.append(f"Expected 9 columns, found {n_cols}")
    if n_rows < 1000:
        issues.append(f"Expected around 1030 rows, found {n_rows}")
    missing = df.isna().sum().to_dict()
    if any(v > 0 for v in missing.values()):
        issues.append(f"Missing values detected: {missing}")
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            issues.append(f"Column {col} is not numeric ({df[col].dtype})")
    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "missing": {k: int(v) for k, v in missing.items()},
        "duplicates": int(df.duplicated().sum()),
        "dtypes": dtypes,
        "issues": issues,
        "valid": len(issues) == 0,
    }


def save_processed(df: pd.DataFrame, path: Path | None = None) -> Path:
    dest = path or PROCESSED_CSV
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return dest


def load_or_prepare() -> pd.DataFrame:
    df = load_raw_dataframe()
    report = validate_dataset(df)
    if not report["valid"]:
        raise ValueError(f"Dataset validation failed: {report['issues']}")
    save_processed(df)
    return df
