"""Central configuration: file locations and modelling constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_FILE = DATA_DIR / "cardio_train.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"

# The Kaggle file is semicolon-separated.
CSV_SEPARATOR = ";"

TARGET = "cardio"
ID_COLUMN = "id"
RAW_COLUMNS = [
    "id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "cardio",
]

# Features used by the models (after feature engineering in src/data.py).
FEATURES = [
    "age_years", "gender", "height", "weight", "bmi",
    "ap_hi", "ap_lo", "pulse_pressure",
    "cholesterol", "gluc", "smoke", "alco", "active",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
