"""Model training, cross-validation and model selection."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CV_FOLDS, RANDOM_STATE, TEST_SIZE
from src.evaluate import evaluate_model


def build_models() -> dict:
    """Candidate models. Scaling is only needed for the linear model."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


def split_data(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def train_and_select(X: pd.DataFrame, y: pd.Series, models_dir: Path, reports_dir: Path):
    """Compare candidates with cross-validated ROC AUC, refit the best on the
    training data and report its test-set performance."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_results = {}
    for name, model in build_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_results[name] = {"cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std())}
        print(f"{name:<22} CV ROC AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_results, key=lambda k: cv_results[k]["cv_roc_auc_mean"])
    print(f"\nSelected model: {best_name}")

    # Refit every candidate on the full training set so test results are comparable.
    fitted, test_metrics = {}, {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        fitted[name] = model
        test_metrics[name] = evaluate_model(model, X_test, y_test)

    best_model = fitted[best_name]
    joblib.dump(best_model, models_dir / "best_model.joblib")

    summary = {
        "selected_model": best_name,
        "cv": cv_results,
        "test": test_metrics,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return {
        "best_name": best_name,
        "best_model": best_model,
        "models": fitted,
        "X_test": X_test,
        "y_test": y_test,
        "summary": summary,
    }
