import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"

LABEL_NAMES = {0: "No Change", 1: "Change"}


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved → {path}")


def plot_label_balance(df: pd.DataFrame):
    counts = df["label"].value_counts().sort_index()
    labels = [LABEL_NAMES.get(int(v), str(v)) for v in counts.index]
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    bars = ax.bar(labels, counts.values, color=["#00d4ff", "#7b2fff"], edgecolor="#222")
    ax.set_title("Class Balance — Change vs No Change", color="#eee")
    ax.set_ylabel("Pixel Count", color="#ccc")
    ax.tick_params(colors="#aaa")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", color="#fff", fontsize=10)
    ax.grid(axis="y", alpha=0.2, color="#444")
    fig.patch.set_facecolor("#0e1117")
    _save(fig, RESULTS_DIR / "07_label_balance.png")


def plot_feature_correlation(df: pd.DataFrame):
    cols = [c for c in df.columns if c not in {"label", "block_id"}]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10), facecolor="#0e1117")
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", color="#eee", fontsize=8)
    ax.set_yticklabels(cols, color="#eee", fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            text = f"{corr.iloc[i, j]:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="#000" if abs(corr.iloc[i,j]) > 0.5 else "#fff", fontsize=7)
    ax.set_title("Feature Correlation Matrix", color="#eee")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.ax.tick_params(colors="#ccc")
    fig.patch.set_facecolor("#0e1117")
    _save(fig, RESULTS_DIR / "08_feature_correlation.png")


def plot_ndvi_vs_change(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    colors = df["label"].map({0: "#00d4ff", 1: "#7b2fff"})
    ax.scatter(df["NDVI_Rabi"], df["raw_change"], c=colors, alpha=0.25, s=5)
    ax.set_title("NDVI_Rabi vs Raw Change — Colored by Label", color="#eee")
    ax.set_xlabel("NDVI_Rabi", color="#ccc")
    ax.set_ylabel("Raw Change", color="#ccc")
    ax.tick_params(colors="#aaa")
    legend_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#00d4ff", markersize=8, label="No Change"),
                      plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#7b2fff", markersize=8, label="Change")]
    ax.legend(handles=legend_handles, facecolor="#111", edgecolor="#444", labelcolor="#eee")
    ax.grid(alpha=0.2, color="#444")
    fig.patch.set_facecolor("#0e1117")
    _save(fig, RESULTS_DIR / "09_ndvi_vs_change_scatter.png")


def plot_raw_change_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    for label, color, label_name in [(0, "#00d4ff", "No Change"), (1, "#7b2fff", "Change")]:
        values = df.loc[df["label"] == label, "raw_change"].dropna()
        ax.hist(values, bins=100, alpha=0.65, color=color, label=label_name, density=True)

    ax.set_title("Raw Change Distribution by Class", color="#eee")
    ax.set_xlabel("Raw Change", color="#ccc")
    ax.set_ylabel("Density", color="#ccc")
    ax.tick_params(colors="#aaa")
    ax.legend(framealpha=0.25, facecolor="#111", edgecolor="#444", labelcolor="#eee")
    ax.grid(alpha=0.2, color="#444")
    fig.patch.set_facecolor("#0e1117")
    _save(fig, RESULTS_DIR / "10_raw_change_distribution.png")


def plot_ndvi_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    for label, color, label_name in [(0, "#00d4ff", "No Change"), (1, "#7b2fff", "Change")]:
        values = df.loc[df["label"] == label, "NDVI_Rabi"].dropna()
        ax.hist(values, bins=80, alpha=0.7, color=color, label=label_name, density=True)

    ax.set_title("NDVI_Rabi Distribution by Class", color="#eee")
    ax.set_xlabel("NDVI_Rabi", color="#ccc")
    ax.set_ylabel("Density", color="#ccc")
    ax.tick_params(colors="#aaa")
    ax.legend(framealpha=0.25, facecolor="#111", edgecolor="#444", labelcolor="#eee")
    ax.grid(alpha=0.2, color="#444")
    fig.patch.set_facecolor("#0e1117")
    _save(fig, RESULTS_DIR / "11_ndvi_rabi_distribution.png")


def main():
    df = pd.read_csv(FEATURES_CSV)
    if "label" not in df.columns:
        raise ValueError("Expected label column in features CSV.")
    plot_label_balance(df)
    plot_feature_correlation(df)
    if "NDVI_Rabi" in df.columns and "raw_change" in df.columns:
        plot_ndvi_vs_change(df)
        plot_raw_change_distribution(df)
        plot_ndvi_distribution(df)
    else:
        print("Skipping NDVI vs change scatter and raw change distribution: required columns missing.")


if __name__ == "__main__":
    main()
