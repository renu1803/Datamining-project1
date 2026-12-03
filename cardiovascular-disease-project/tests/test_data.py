import pandas as pd
import pytest

from config import FEATURES, RAW_COLUMNS, TARGET
from src.data import add_features, clean, load_raw, split_xy


def make_row(**overrides):
    row = {
        "id": 1, "age": 18393, "gender": 2, "height": 168, "weight": 62.0,
        "ap_hi": 110, "ap_lo": 80, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1, "cardio": 0,
    }
    row.update(overrides)
    return row


def frame(*rows):
    return pd.DataFrame(list(rows))


def test_clean_keeps_valid_rows():
    df = frame(make_row(), make_row(id=2, age=20000))
    assert len(clean(df)) == 2


def test_clean_removes_exact_duplicates():
    df = frame(make_row(), make_row())  # identical, including id
    assert len(clean(df)) == 1


def test_clean_removes_implausible_blood_pressure():
    df = frame(
        make_row(id=1),
        make_row(id=2, ap_hi=-150, ap_lo=80),      # negative pressure
        make_row(id=3, ap_hi=120, ap_lo=900),      # diastolic far too high
        make_row(id=4, ap_hi=80, ap_lo=90),        # systolic below diastolic
    )
    cleaned = clean(df)
    assert len(cleaned) == 1


def test_clean_removes_implausible_body_measures():
    df = frame(
        make_row(id=1, height=60),                 # too short
        make_row(id=2, weight=500),                # too heavy
        make_row(id=3, height=170, weight=70),
    )
    cleaned = clean(df)
    assert list(cleaned["height"]) == [170]


def test_clean_drops_id_column():
    cleaned = clean(frame(make_row()))
    assert "id" not in cleaned.columns


def test_add_features_computes_age_bmi_and_pulse_pressure():
    df = clean(frame(make_row(age=365 * 50, height=200, weight=80, ap_hi=130, ap_lo=85)))
    out = add_features(df)
    assert out.loc[0, "age_years"] == pytest.approx(50.0, abs=0.1)
    assert out.loc[0, "bmi"] == pytest.approx(80 / 2.0**2)
    assert out.loc[0, "pulse_pressure"] == 45


def test_split_xy_returns_expected_columns():
    df = add_features(clean(frame(make_row(), make_row(id=2, age=20000, cardio=1))))
    X, y = split_xy(df)
    assert list(X.columns) == FEATURES
    assert set(y.unique()) <= {0, 1}
    assert TARGET not in X.columns


def test_load_raw_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "missing.csv")


def test_load_raw_reads_semicolon_separated_file(tmp_path):
    path = tmp_path / "cardio.csv"
    frame(make_row()).to_csv(path, sep=";", index=False)
    df = load_raw(path)
    assert list(df.columns) == RAW_COLUMNS


def test_load_raw_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError):
        load_raw(path)
