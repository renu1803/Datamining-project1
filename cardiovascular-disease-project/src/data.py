"""Loading, validation, cleaning and feature engineering."""
from pathlib import Path

import pandas as pd

from config import CSV_SEPARATOR, FEATURES, ID_COLUMN, RAW_COLUMNS, TARGET

# Physiologically plausible ranges used to remove data-entry errors.
VALID_RANGES = {
    "height": (100, 250),     # cm
    "weight": (30, 200),      # kg
    "ap_hi": (90, 250),       # systolic blood pressure, mmHg
    "ap_lo": (60, 180),       # diastolic blood pressure, mmHg
}


def load_raw(path: Path) -> pd.DataFrame:
    """Read the Kaggle cardiovascular CSV and check its columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path.resolve()}. Download cardio_train.csv from "
            "Kaggle (sulianova/cardiovascular-disease-dataset) and place it in data/."
        )
    df = pd.read_csv(path, sep=CSV_SEPARATOR)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, missing values and implausible measurements.

    The age column is stored in days; it is converted to years by feature engineering.
    """
    out = df.copy()
    out = out.drop_duplicates()
    out = out.dropna(subset=RAW_COLUMNS)

    for col, (low, high) in VALID_RANGES.items():
        out = out[out[col].between(low, high)]

    # Systolic pressure must be higher than diastolic pressure.
    out = out[out["ap_hi"] > out["ap_lo"]]

    if ID_COLUMN in out.columns:
        out = out.drop(columns=ID_COLUMN)

    return out.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features: age in years, BMI and pulse pressure."""
    out = df.copy()
    out["age_years"] = (out["age"] / 365.25).round(1)
    out["bmi"] = out["weight"] / (out["height"] / 100) ** 2
    out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
    return out


def prepare(path: Path) -> pd.DataFrame:
    """Full preprocessing: load, clean and add features."""
    return add_features(clean(load_raw(path)))


def split_xy(df: pd.DataFrame):
    """Return the feature matrix and target vector."""
    return df[FEATURES], df[TARGET]
