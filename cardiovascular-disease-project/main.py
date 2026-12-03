"""Run the full pipeline: clean data, EDA, train models, evaluate, save outputs.

Usage:
    python main.py                       # uses data/cardio_train.csv
    python main.py --data path/to/file.csv
    python main.py --skip-eda            # faster re-runs
"""
import argparse
import sys
from pathlib import Path

from config import BEST_MODEL_FILE, FIGURES_DIR, MODELS_DIR, RAW_DATA_FILE, REPORTS_DIR, TARGET
from src.data import prepare, split_xy
from src.eda import run_eda
from src.evaluate import create_report_figures
from src.train import train_and_select


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cardiovascular disease prediction pipeline")
    parser.add_argument("--data", type=Path, default=RAW_DATA_FILE, help="Path to cardio_train.csv")
    parser.add_argument("--skip-eda", action="store_true", help="Do not regenerate EDA figures")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    print("1. Loading and cleaning data")
    try:
        df = prepare(args.data)
    except (FileNotFoundError, ValueError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(f"   Rows after cleaning: {len(df):,}")
    print(f"   Target balance: {df[TARGET].value_counts(normalize=True).round(3).to_dict()}")

    if not args.skip_eda:
        print("\n2. Exploratory analysis -> reports/figures")
        run_eda(df, FIGURES_DIR)

    print("\n3. Training and comparing models")
    X, y = split_xy(df)
    result = train_and_select(X, y, MODELS_DIR, REPORTS_DIR)

    print("\n4. Evaluation figures -> reports/figures")
    create_report_figures(result, result["X_test"], result["y_test"], FIGURES_DIR)

    best = result["summary"]["test"][result["best_name"]]
    print("\nTest-set results for the selected model:")
    for metric, value in best.items():
        print(f"   {metric:<10} {value:.4f}")
    print(f"\nModel saved to {BEST_MODEL_FILE}")
    print(f"Metrics saved to {REPORTS_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
