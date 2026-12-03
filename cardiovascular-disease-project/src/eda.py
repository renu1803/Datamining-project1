"""Exploratory data analysis: saves summary figures to reports/figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without needing a display

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from config import TARGET  # noqa: E402


def target_balance(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=TARGET, data=df, hue=TARGET, palette="Set2", legend=False)
    ax.set_xticks([0, 1], ["No disease", "Disease"])
    ax.set_title("Target balance")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out_dir / "target_balance.png", dpi=120)
    plt.close()


def numeric_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    cols = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "weight"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.flat, cols):
        sns.histplot(data=df, x=col, hue=TARGET, bins=40, element="step", ax=ax, palette="Set1")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(out_dir / "numeric_distributions.png", dpi=120)
    plt.close()


def categorical_rates(df: pd.DataFrame, out_dir: Path) -> None:
    cols = ["cholesterol", "gluc", "smoke", "alco", "active", "gender"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.flat, cols):
        rate = df.groupby(col)[TARGET].mean().reset_index()
        sns.barplot(x=col, y=TARGET, data=rate, ax=ax, color="steelblue")
        ax.set_title(f"Disease rate by {col}")
        ax.set_ylabel("Share with disease")
    plt.tight_layout()
    plt.savefig(out_dir / "categorical_rates.png", dpi=120)
    plt.close()


def correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    corr = df.select_dtypes("number").corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=120)
    plt.close()


def run_eda(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_balance(df, out_dir)
    numeric_distributions(df, out_dir)
    categorical_rates(df, out_dir)
    correlation_heatmap(df, out_dir)
