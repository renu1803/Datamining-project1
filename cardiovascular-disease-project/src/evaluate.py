"""Evaluation metrics and diagnostic plots."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import RANDOM_STATE  # noqa: E402


def evaluate_model(model, X, y) -> dict:
    """Standard binary classification metrics at the 0.5 threshold."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def plot_roc_curves(models: dict, X, y, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X, y, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curves on the test set")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=120)
    plt.close()


def plot_confusion(model, X, y, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X, y, display_labels=["No disease", "Disease"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion matrix (best model)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close()


def plot_feature_importance(model, X, y, out_dir: Path, sample_size: int = 5000) -> None:
    """Permutation importance works for any model type, so it is used here."""
    n = min(sample_size, len(X))
    sample = X.sample(n=n, random_state=RANDOM_STATE)
    y_sample = y.loc[sample.index]
    result = permutation_importance(
        model, sample, y_sample, scoring="roc_auc", n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1
    )
    importance = pd.Series(result.importances_mean, index=X.columns).sort_values()

    plt.figure(figsize=(7, 5))
    importance.plot(kind="barh", color="steelblue")
    plt.title("Permutation feature importance (drop in ROC AUC)")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=120)
    plt.close()


def plot_model_comparison(summary: dict, out_dir: Path) -> None:
    names = list(summary["cv"].keys())
    cv_means = [summary["cv"][n]["cv_roc_auc_mean"] for n in names]
    test_aucs = [summary["test"][n]["roc_auc"] for n in names]

    x = np.arange(len(names))
    plt.figure(figsize=(8, 4.5))
    plt.bar(x - 0.2, cv_means, 0.4, label="CV ROC AUC (train)")
    plt.bar(x + 0.2, test_aucs, 0.4, label="ROC AUC (test)")
    plt.xticks(x, names, rotation=10)
    plt.ylim(0.5, 1.0)
    plt.ylabel("ROC AUC")
    plt.title("Model comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=120)
    plt.close()


def create_report_figures(result: dict, X_test, y_test, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_roc_curves(result["models"], X_test, y_test, out_dir)
    plot_confusion(result["best_model"], X_test, y_test, out_dir)
    plot_feature_importance(result["best_model"], X_test, y_test, out_dir)
    plot_model_comparison(result["summary"], out_dir)
