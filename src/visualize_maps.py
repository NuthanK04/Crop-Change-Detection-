"""
visualize_maps.py
-----------------
Visualization for the CropLand Change Detection pipeline.

Plots:
  1. NDVI feature distributions by class
  2. All 14 feature distributions (grid)
  3. Predicted change probability map (raster spatial view)
  4. Stacking layer probabilities comparison (RF vs XGB vs LGB vs Meta)

Usage:
    python src/visualize_maps.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from pathlib import Path
from loguru import logger

RESULTS_DIR = Path("results")

# Dark theme palette
DARK_BG    = "#0e1117"
ACCENT_1   = "#00d4ff"
ACCENT_2   = "#7b2fff"
CHANGE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "change", ["#2c7bb6", "#ffffbf", "#d7191c"]
)

FEATURE_GROUPS = {
    "Vegetation": ["NDVI_Kharif", "NDVI_Rabi", "NDVI_Change",
                   "EVI_Kharif", "EVI_Rabi",
                   "SAVI_Kharif", "SAVI_Rabi", "RVI_Kharif"],
    "Water":      ["NDWI_Kharif", "NDWI_Rabi", "MNDWI_Change"],
    "Soil":       ["BSI_Kharif", "BSI_Rabi", "BSI_Change"],
}


# ── 1. Feature Distributions ──────────────────────────────────────────────────

def plot_feature_distributions(
    df: pd.DataFrame,
    label_col: str = "label",
    save_path: str | Path = RESULTS_DIR / "feature_distributions.png",
) -> None:
    """
    4×4 grid of histograms for all 14 features, stratified by class label.
    """
    from feature_engineering import FEATURE_NAMES
    features = [f for f in FEATURE_NAMES if f in df.columns]
    ncols, nrows = 4, -(-len(features) // 4)    # ceil divide

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows), facecolor=DARK_BG)
    axes = axes.ravel()

    for ax in axes:
        ax.set_facecolor(DARK_BG)

    cls_colors = {0: ACCENT_1, 1: ACCENT_2}
    cls_labels = {0: "No Change", 1: "Change"}

    for i, feat in enumerate(features):
        ax = axes[i]
        for cls_val, color in cls_colors.items():
            subset = df[df[label_col] == cls_val][feat].dropna()
            ax.hist(subset, bins=50, alpha=0.7, color=color,
                    label=cls_labels[cls_val], density=True, linewidth=0)
        ax.set_title(feat, fontsize=10, color="#eee")
        ax.set_xlabel("Value", fontsize=8, color="#aaa")
        ax.tick_params(colors="#888", labelsize=7)
        ax.spines[:].set_color("#333")
        if i == 0:
            ax.legend(fontsize=8, framealpha=0.3)

    # Hide unused axes
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions — CropLand Change Detection", fontsize=14, color="#eee", y=1.01)
    plt.tight_layout()
    _save(fig, save_path)


# ── 2. Change Probability Map ─────────────────────────────────────────────────

def plot_change_map(
    prob_map: np.ndarray,
    title: str = "Change Probability Map",
    threshold: float = 0.5,
    save_path: str | Path = RESULTS_DIR / "change_probability_map.png",
) -> None:
    """
    Display a spatial probability map [H, W] with a binary overlay at threshold.

    Args:
        prob_map:  2-D array of P(Change) values in [0, 1].
        threshold: Boundary displayed as a contour.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)

    # Probability
    ax = axes[0]
    ax.set_facecolor(DARK_BG)
    im = ax.imshow(prob_map, cmap=CHANGE_CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.contour(prob_map, levels=[threshold], colors="#fff", linewidths=0.5, alpha=0.7)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("P(Change)", color="#ccc")
    ax.set_title("Predicted Change Probability", fontsize=12, color="#eee")
    ax.axis("off")

    # Hard prediction
    ax2 = axes[1]
    ax2.set_facecolor(DARK_BG)
    binary = (prob_map >= threshold).astype(np.uint8)
    binary_cmap = mcolors.ListedColormap([ACCENT_1, ACCENT_2])
    im2 = ax2.imshow(binary, cmap=binary_cmap, vmin=0, vmax=1, interpolation="nearest")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02, ticks=[0.25, 0.75])
    cbar2.ax.set_yticklabels(["No Change", "Change"], color="#ccc")
    ax2.set_title(f"Binary Prediction (threshold={threshold})", fontsize=12, color="#eee")
    ax2.axis("off")

    fig.suptitle(title, fontsize=14, color="#eee")
    plt.tight_layout()
    _save(fig, save_path)


# ── 3. Stacking Layer Comparison ──────────────────────────────────────────────

def plot_stacking_comparison(
    y_true: np.ndarray,
    base_proba_df: pd.DataFrame,
    meta_proba: np.ndarray,
    save_path: str | Path = RESULTS_DIR / "stacking_layer_comparison.png",
) -> None:
    """
    Violin plot comparing P(Change) distributions for each base learner
    and the meta-model, split by true class.
    """
    cols = list(base_proba_df.columns) + ["P_change_meta"]
    full = base_proba_df.copy()
    full["P_change_meta"] = meta_proba
    full["label"] = y_true

    long = full.melt(id_vars="label", value_vars=cols,
                     var_name="Model", value_name="P_Change")

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import seaborn as sns
        except ImportError:
            logger.warning("seaborn not installed, skipping stacking comparison plot.")
            return

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    palette = {0: ACCENT_1, 1: ACCENT_2}
    sns.violinplot(
        data=long, x="Model", y="P_Change", hue="label",
        split=True, inner="quart", palette=palette,
        linewidth=0.8, ax=ax,
    )
    ax.set_title("Layer 1 vs Layer 2 Probability Distributions", fontsize=13, color="#eee")
    ax.set_xlabel("Model", color="#ccc")
    ax.set_ylabel("P(Change)", color="#ccc")
    ax.tick_params(colors="#aaa")
    ax.spines[:].set_color("#333")
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles, ["No Change", "Change"], framealpha=0.3, labelcolor="#eee")
    ax.grid(axis="y", alpha=0.15)
    plt.tight_layout()
    _save(fig, save_path)


# ── Helper ────────────────────────────────────────────────────────────────────

def _save(fig, path):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Saved → {path}")


if __name__ == "__main__":
    # Demo with synthetic data
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({
        "NDVI_Kharif":  rng.uniform(-0.1, 0.8, n),
        "NDVI_Rabi":    rng.uniform(-0.1, 0.9, n),
        "NDVI_Change":  rng.uniform(-0.5, 0.5, n),
        "EVI_Kharif":   rng.uniform(-0.2, 0.7, n),
        "EVI_Rabi":     rng.uniform(-0.2, 0.8, n),
        "SAVI_Kharif":  rng.uniform(-0.1, 0.7, n),
        "SAVI_Rabi":    rng.uniform(-0.1, 0.8, n),
        "RVI_Kharif":   rng.uniform(0, 1, n),
        "NDWI_Kharif":  rng.uniform(-0.5, 0.5, n),
        "NDWI_Rabi":    rng.uniform(-0.5, 0.5, n),
        "MNDWI_Change": rng.uniform(-0.3, 0.4, n),
        "BSI_Kharif":   rng.uniform(-0.3, 0.6, n),
        "BSI_Rabi":     rng.uniform(-0.3, 0.6, n),
        "BSI_Change":   rng.uniform(-0.4, 0.4, n),
        "label":        rng.integers(0, 2, n),
    })
    plot_feature_distributions(df)

    prob_map = rng.uniform(0, 1, (64, 64)).astype(np.float32)
    plot_change_map(prob_map)
    logger.info("Demo plots saved to results/")
