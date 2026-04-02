"""
model_evaluation.py
-------------------
Evaluates the trained StackingEnsemble on the held-out test set.

Metrics reported:
  Regression-style (on predicted probabilities):
    • RMSE  — calibration error between true labels and P(Change)
    • R²    — how much label variance is explained by the probabilities

  Classification (on hard 0/1 predictions):
    • Accuracy
    • F1-Score (macro)
    • Per-class precision / recall / F1
    • Confusion Matrix (saved as PNG)

Saves to results/:
    metrics_summary.csv
    confusion_matrix.png
    roc_curve.png
    feature_importance.png  (per base learner)

Usage:
    python src/model_evaluation.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from loguru import logger

from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, auc,
)

from model_training import load_model, StackingEnsemble

RESULTS_DIR = Path("results")
MODEL_DIR   = Path("models")
CLASS_NAMES = ["No Change", "Change"]

# ── Metric Functions ──────────────────────────────────────────────────────────

def compute_rmse(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """RMSE between true labels and P(Change)."""
    return float(np.sqrt(mean_squared_error(y_true, y_prob)))


def compute_r2(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """R² between true labels and P(Change)."""
    return float(r2_score(y_true, y_prob))


# ── Plots ─────────────────────────────────────────────────────────────────────

def _setup_style():
    plt.rcParams.update({
        "figure.facecolor": "#0e1117",
        "axes.facecolor":   "#0e1117",
        "axes.edgecolor":   "#444",
        "axes.labelcolor":  "#ccc",
        "xtick.color":      "#aaa",
        "ytick.color":      "#aaa",
        "text.color":       "#eee",
        "grid.color":       "#333",
    })


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path = RESULTS_DIR / "confusion_matrix.png",
) -> None:
    _setup_style()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0e1117")
    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap=sns.color_palette("Blues", as_cmap=True),
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        linewidths=0.5, linecolor="#333", ax=ax,
    )
    ax.set_xlabel("Predicted",   fontsize=12)
    ax.set_ylabel("Actual",      fontsize=12)
    ax.set_title("Confusion Matrix — Stacking Ensemble", fontsize=13, pad=10)
    plt.tight_layout()
    _save(fig, save_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str | Path = RESULTS_DIR / "roc_curve.png",
) -> float:
    _setup_style()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc     = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0e1117")
    ax.plot(fpr, tpr, color="#00d4ff", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="#555", lw=1)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Stacking Ensemble", fontsize=13)
    ax.legend(loc="lower right", framealpha=0.3)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    _save(fig, save_path)
    return roc_auc


def plot_feature_importance(
    model: StackingEnsemble,
    feature_names: list[str],
    save_path: str | Path = RESULTS_DIR / "feature_importance.png",
) -> None:
    """Bar plot of feature importances for RF and LGB base learners."""
    _setup_style()
    learners = {
        name: clf
        for name, clf in model.fitted_base_learners
        if hasattr(clf, "feature_importances_")
    }
    n = len(learners)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), facecolor="#0e1117")
    if n == 1:
        axes = [axes]

    colors = ["#00d4ff", "#7b2fff"]
    for ax, (color, (name, clf)) in zip(axes, zip(colors, learners.items())):
        imp = clf.feature_importances_
        idx = np.argsort(imp)
        ax.barh(
            [feature_names[i] for i in idx],
            imp[idx],
            color=color, alpha=0.85,
        )
        ax.set_title(f"{name.upper()} — Feature Importance", fontsize=12)
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.2)

    plt.suptitle("Base Learner Feature Importances", fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, save_path)


def _save(fig, path):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Saved → {path}")


# ── Full Evaluation ───────────────────────────────────────────────────────────

def evaluate(
    model_path: str | Path = MODEL_DIR / "stacking_ensemble.pkl",
    X_test_path: str | Path = MODEL_DIR / "X_test.npy",
    y_test_path: str | Path = MODEL_DIR / "y_test.npy",
) -> dict:
    """
    Load model + test arrays, compute all metrics, save to results/.
    """
    model  = load_model(model_path)
    X_test = np.load(X_test_path)
    y_test = np.load(y_test_path)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # ── Metrics ────────────────────────────────────────────────
    rmse   = compute_rmse(y_test, y_prob)
    r2     = compute_r2(y_test, y_prob)
    acc    = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_bin = f1_score(y_test, y_pred, average="binary")

    logger.info("=" * 52)
    logger.info(f"  RMSE             : {rmse:.6f}")
    logger.info(f"  R²               : {r2:.6f}")
    logger.info(f"  Accuracy         : {acc:.4f}  ({acc*100:.2f}%)")
    logger.info(f"  F1-Score (macro) : {f1_mac:.4f}")
    logger.info(f"  F1-Score (binary): {f1_bin:.4f}")
    logger.info("=" * 52)
    logger.info("\n" + classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # ── Per-base-learner quick stats ───────────────────────────
    base_df = model.base_proba_report(X_test)
    for col in base_df.columns:
        base_acc = accuracy_score(y_test, (base_df[col].values > 0.5).astype(int))
        logger.info(f"  {col:25s}  acc={base_acc:.4f}")

    # ── Plots ──────────────────────────────────────────────────
    roc_auc = plot_roc_curve(y_test, y_prob)
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance(model, model.feature_names)

    # ── Save summary CSV ───────────────────────────────────────
    summary = pd.DataFrame([{
        "RMSE":           rmse,
        "R2":             r2,
        "AUC":            roc_auc,
        "Accuracy":       acc,
        "F1_Macro":       f1_mac,
        "F1_Binary":      f1_bin,
        "Test_Samples":   len(y_test),
        "Positive_Rate":  y_test.mean(),
    }])
    csv_path = RESULTS_DIR / "metrics_summary.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    logger.info(f"Metrics saved → {csv_path}")

    return summary.to_dict(orient="records")[0]


if __name__ == "__main__":
    evaluate()
