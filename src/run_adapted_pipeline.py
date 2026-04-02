"""
run_adapted_pipeline.py
-----------------------
Leakage-free pipeline for chikmagalur_dataset_final.tif (2-band GeoTIFF):
  Band 0 : NDVI_Rabi   (continuous, float32)  ← features derived HERE ONLY
  Band 1 : Change      (continuous, float32)  ← label derived from here ONLY

Feature set (Band 0 only — no leakage):
  1.  NDVI_Rabi              raw NDVI
  2.  NDVI_Rabi_sq           quadratic
  3.  NDVI_Rabi_cube         cubic
  4.  NDVI_Rabi_log          log(NDVI_Rabi + 1)
  5.  NDVI_Rabi_inv          inverse magnitude
  6.  NDVI_Rabi_sigmoid      sigmoid activation
  7.  Local_Mean_3x3         neighbourhood mean (3×3 window)
  8.  Local_Std_3x3          neighbourhood std  (3×3 window)
  9.  Local_Range_5x5        neighbourhood range (max-min, 5×5 window)
  10. Local_Grad_Mag         Sobel gradient magnitude

Label (Band 1 only — independent of features):
  1 = Change   (|NDVI_Change| > 75th-percentile of |NDVI_Change|)
  0 = No Change

Spatial Block CV is added as a second validation pass.

Run:
    python src/run_adapted_pipeline.py
"""

import sys, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
from loguru import logger
from scipy.ndimage import uniform_filter, generic_filter, sobel
from sklearn.model_selection import StratifiedKFold, train_test_split, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import rasterio
from rasterio.enums import Resampling

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
RASTER       = Path("data/raw/chikmagalur_dataset_final.tif")
PROC_DIR     = Path("data/processed");  PROC_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR    = Path("models");           MODEL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR      = Path("results");          RES_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_FOLDS      = 5
DOWNSAMPLE   = 10          # read every Nth pixel for the full spatial pipeline

DARK_BG = "#0e1117"
C0      = "#2196F3"   # No Change — blue
C1      = "#FF5252"   # Change    — red

# ── Feature columns (ALL from Band 0 only) ────────────────────────────────────
FEATURE_NAMES = [
    "NDVI_Rabi",           # raw NDVI
    "NDVI_Rabi_sq",        # quadratic
    "NDVI_Rabi_cube",      # cubic
    "NDVI_Rabi_log",       # log(r + 1)
    "NDVI_Rabi_inv",       # 1 / (|r| + 0.1)
    "NDVI_Rabi_sigmoid",   # σ(5r)
    "Local_Mean_3x3",      # spatial mean in 3×3 window
    "Local_Std_3x3",       # spatial std in 3×3 window
    "Local_Range_5x5",     # spatial range in 5×5 window
    "Local_Grad_Mag",      # Sobel gradient magnitude
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD & COMPUTE SPATIAL FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_spatial_features(ndvi_2d: np.ndarray) -> dict[str, np.ndarray]:
    """
    Given a 2-D NDVI_Rabi map, return pixel-level spatial context features.
    All convolutions operate on Band 0 only — zero leakage.
    """
    r = ndvi_2d.astype(np.float64)

    # Mean in a 3×3 window
    local_mean = uniform_filter(r, size=3, mode="reflect")

    # Std in a 3×3 window
    local_sq   = uniform_filter(r ** 2, size=3, mode="reflect")
    local_std  = np.sqrt(np.clip(local_sq - local_mean ** 2, 0, None))

    # Range in a 5×5 window
    local_max  = generic_filter(r, np.max, size=5, mode="reflect")
    local_min  = generic_filter(r, np.min, size=5, mode="reflect")
    local_range = local_max - local_min

    # Gradient magnitude (Sobel)
    gx = sobel(r, axis=1, mode="reflect")
    gy = sobel(r, axis=0, mode="reflect")
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    return {
        "Local_Mean_3x3":  local_mean.astype(np.float32),
        "Local_Std_3x3":   local_std.astype(np.float32),
        "Local_Range_5x5": local_range.astype(np.float32),
        "Local_Grad_Mag":  grad_mag.astype(np.float32),
    }


def load_and_extract(downsample: int = DOWNSAMPLE) -> tuple[pd.DataFrame, np.ndarray, int, int]:
    """
    Load the raster at 1/downsample resolution, compute all features
    (Band 0 only) and the label (Band 1 only), return a DataFrame.
    Also returns the raw 2-band array and spatial dimensions for visualization.
    """
    logger.info("=" * 60)
    logger.info("STEP 1 — Load raster & extract leakage-free features")
    logger.info("=" * 60)

    with rasterio.open(RASTER) as src:
        H = src.height // downsample
        W = src.width  // downsample
        data = src.read(
            out_shape=(src.count, H, W),
            resampling=Resampling.average
        ).astype(np.float32)

    logger.info(f"  Loaded downsampled raster: shape={data.shape}  ({H}×{W} px)")

    ndvi_2d   = data[0]          # [H, W] — features source
    change_2d = data[1]          # [H, W] — label source (NEVER used as feature)

    # ── Pointwise (non-spatial) transforms of Band 0 ──────────────────────────
    eps   = 1e-6
    r     = ndvi_2d.ravel().astype(np.float32)
    r_pos = np.clip(r + 1.0, eps, None)

    # ── Spatial features computed on the 2-D grid ─────────────────────────────
    spat = _compute_spatial_features(ndvi_2d)

    # ── Flatten label (from Band 1 only) ──────────────────────────────────────
    ch = change_2d.ravel().astype(np.float32)

    # Valid mask (both bands must be finite)
    valid = np.isfinite(r) & np.isfinite(ch)

    def v(arr): return arr[valid]

    df = pd.DataFrame({
        "NDVI_Rabi":          v(r),
        "NDVI_Rabi_sq":       v(r ** 2),
        "NDVI_Rabi_cube":     v(r ** 3),
        "NDVI_Rabi_log":      v(np.log(r_pos)),
        "NDVI_Rabi_inv":      v(1.0 / (np.abs(r) + 0.1)),
        "NDVI_Rabi_sigmoid":  v(1.0 / (1.0 + np.exp(-r * 5))),
        "Local_Mean_3x3":     v(spat["Local_Mean_3x3"].ravel()),
        "Local_Std_3x3":      v(spat["Local_Std_3x3"].ravel()),
        "Local_Range_5x5":    v(spat["Local_Range_5x5"].ravel()),
        "Local_Grad_Mag":     v(spat["Local_Grad_Mag"].ravel()),
    }).astype(np.float32)

    # Label: |Change| > 75th percentile (only Band 1 used)
    ch_valid = v(ch)
    threshold = float(np.percentile(np.abs(ch_valid), 75))
    df["label"]      = (np.abs(ch_valid) > threshold).astype(np.int32)
    df["raw_change"] = ch_valid    # kept only for spatial reconstruction

    # Spatial block index (for block CV) — divide image into 10×10 blocks
    n_blocks   = 10
    row_idx, col_idx = np.divmod(np.where(valid)[0], W)
    block_row = (row_idx // (H // n_blocks)).clip(0, n_blocks - 1)
    block_col = (col_idx // (W // n_blocks)).clip(0, n_blocks - 1)
    df["block_id"] = (block_row * n_blocks + block_col).astype(np.int32)

    logger.info(f"  Valid pixels : {len(df):,}")
    logger.info(f"  Change threshold (75th pct |change|) : {threshold:.4f}")
    logger.info(f"  Class 0 (No Change) : {(df['label']==0).sum():,}")
    logger.info(f"  Class 1 (Change)    : {(df['label']==1).sum():,}")
    df.to_csv(PROC_DIR / "features.csv", index=False)
    logger.info(f"  Saved → {PROC_DIR / 'features.csv'}")

    return df, data, H, W


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  STACKING ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════════

class StackingEnsemble:
    base_learner_names = ["rf", "xgb", "lgb"]
    feature_names      = FEATURE_NAMES

    def __init__(self):
        self.base_learners = [
            ("rf",  RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)),
            ("xgb", XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", use_label_encoder=False,
                n_jobs=-1, random_state=RANDOM_STATE)),
            ("lgb", LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.05,
                num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                class_weight="balanced", n_jobs=-1,
                random_state=RANDOM_STATE, verbose=-1)),
        ]
        self.meta_model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr",     LogisticRegression(C=1.0, max_iter=1000,
                                          random_state=RANDOM_STATE)),
        ])
        self.fitted_base_learners = []

    def _oof(self, X, y):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
        oof = np.zeros((len(X), len(self.base_learners)), dtype=np.float32)
        for fold, (tri, vali) in enumerate(skf.split(X, y), 1):
            for ci, (name, clf) in enumerate(self.base_learners):
                clf.fit(X[tri], y[tri])
                oof[vali, ci] = clf.predict_proba(X[vali])[:, 1]
            logger.info(f"    Fold {fold}/{N_FOLDS} complete")
        return oof

    def fit(self, X, y):
        logger.info("  OOF generation …"); oof = self._oof(X, y)
        logger.info("  Full-data refit …")
        self.fitted_base_learners = []
        for name, clf in self.base_learners:
            clf.fit(X, y)
            self.fitted_base_learners.append((name, clf))
        logger.info("  Meta-model fit …")
        self.meta_model.fit(oof, y)
        return self

    def _l1(self, X):
        return np.column_stack(
            [c.predict_proba(X)[:, 1] for _, c in self.fitted_base_learners]
        ).astype(np.float32)

    def predict_proba(self, X): return self.meta_model.predict_proba(self._l1(X))
    def predict(self, X):       return self.meta_model.predict(self._l1(X))


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  TRAIN
# ═══════════════════════════════════════════════════════════════════════════════

def train(df: pd.DataFrame):
    logger.info("=" * 60)
    logger.info("STEP 2 — Training Stacking Ensemble (RF + XGB + LGB → LR)")
    logger.info("=" * 60)

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)

    # Subsample for manageable training (≤500 k pixels)
    MAX_TRAIN = 500_000
    if len(X) > MAX_TRAIN:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(X), MAX_TRAIN, replace=False)
        X, y = X[idx], y[idx]
        logger.info(f"  Subsampled to {MAX_TRAIN:,} pixels")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)
    logger.info(f"  Train={len(y_tr):,}  Val={len(y_val):,}  Test={len(y_test):,}")

    model = StackingEnsemble()
    model.fit(X_tr, y_tr)

    y_val_pred = model.predict(X_val)
    logger.info(f"  Val  Acc={accuracy_score(y_val, y_val_pred):.4f}  "
                f"F1-Macro={f1_score(y_val, y_val_pred, average='macro'):.4f}")

    joblib.dump(model, MODEL_DIR / "stacking_ensemble.pkl")
    np.save(MODEL_DIR / "X_test.npy", X_test)
    np.save(MODEL_DIR / "y_test.npy", y_test)
    logger.info(f"  Model saved → {MODEL_DIR / 'stacking_ensemble.pkl'}")
    return model, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  SPATIAL BLOCK CV (secondary validation — no train/test spatial bleed)
# ═══════════════════════════════════════════════════════════════════════════════

def spatial_block_cv(df: pd.DataFrame) -> dict:
    """
    Leave-one-block-out cross-validation.
    Each fold: train on all blocks except one, test on held-out block.
    Avoids spatial autocorrelation bias in the accuracy estimate.
    """
    logger.info("=" * 60)
    logger.info("STEP 3 — Spatial Block Cross-Validation")
    logger.info("=" * 60)

    # Subsample to 200 k for speed
    MAX_CV = 200_000
    df_cv = df.sample(min(MAX_CV, len(df)), random_state=RANDOM_STATE)
    X_cv = df_cv[FEATURE_NAMES].values.astype(np.float32)
    y_cv = df_cv["label"].values.astype(np.int32)
    blocks = df_cv["block_id"].values

    gkf = GroupKFold(n_splits=min(10, len(np.unique(blocks))))
    fold_accs, fold_f1s, fold_aucs = [], [], []

    for fold, (tri, vali) in enumerate(gkf.split(X_cv, y_cv, groups=blocks), 1):
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=8, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(X_cv[tri], y_cv[tri])
        yp = clf.predict(X_cv[vali])
        ypr = clf.predict_proba(X_cv[vali])[:, 1]
        fold_accs.append(accuracy_score(y_cv[vali], yp))
        fold_f1s.append(f1_score(y_cv[vali], yp, average="macro"))
        fold_aucs.append(auc(*roc_curve(y_cv[vali], ypr)[:2]))
        logger.info(f"  Block Fold {fold:2d}: Acc={fold_accs[-1]:.4f}  "
                    f"F1={fold_f1s[-1]:.4f}  AUC={fold_aucs[-1]:.4f}")

    results = {
        "block_cv_acc_mean": float(np.mean(fold_accs)),
        "block_cv_acc_std":  float(np.std(fold_accs)),
        "block_cv_f1_mean":  float(np.mean(fold_f1s)),
        "block_cv_f1_std":   float(np.std(fold_f1s)),
        "block_cv_auc_mean": float(np.mean(fold_aucs)),
        "block_cv_auc_std":  float(np.std(fold_aucs)),
    }
    logger.info("  ── Spatial Block CV Summary ──────────────────────────")
    logger.info(f"  Acc  : {results['block_cv_acc_mean']:.4f} ± {results['block_cv_acc_std']:.4f}")
    logger.info(f"  F1   : {results['block_cv_f1_mean']:.4f} ± {results['block_cv_f1_std']:.4f}")
    logger.info(f"  AUC  : {results['block_cv_auc_mean']:.4f} ± {results['block_cv_auc_std']:.4f}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(model: StackingEnsemble, X_test, y_test, block_cv: dict):
    logger.info("=" * 60)
    logger.info("STEP 4 — Held-out Test Evaluation")
    logger.info("=" * 60)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    rmse    = float(np.sqrt(mean_squared_error(y_test, y_prob)))
    r2      = float(r2_score(y_test, y_prob))
    acc     = float(accuracy_score(y_test, y_pred))
    f1_mac  = float(f1_score(y_test, y_pred, average="macro"))
    f1_bin  = float(f1_score(y_test, y_pred, average="binary"))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    logger.info(f"  RMSE       : {rmse:.6f}")
    logger.info(f"  R²         : {r2:.6f}")
    logger.info(f"  AUC-ROC    : {roc_auc:.4f}")
    logger.info(f"  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)")
    logger.info(f"  F1-Macro   : {f1_mac:.4f}")
    logger.info(f"  F1-Binary  : {f1_bin:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred,
                                             target_names=["No Change", "Change"]))

    # Save metrics CSV
    pd.DataFrame([{
        "RMSE": rmse, "R2": r2, "AUC": roc_auc,
        "Accuracy": acc, "F1_Macro": f1_mac, "F1_Binary": f1_bin,
        "Test_Samples": len(y_test),
        **{k: round(v, 4) for k, v in block_cv.items()},
    }]).to_csv(RES_DIR / "metrics_summary.csv", index=False)

    return dict(rmse=rmse, r2=r2, auc=roc_auc, acc=acc,
                f1_mac=f1_mac, f1_bin=f1_bin,
                y_prob=y_prob, y_pred=y_pred, fpr=fpr, tpr=tpr)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _style(fig, axes=None):
    fig.patch.set_facecolor(DARK_BG)
    for ax in (axes or []):
        ax.set_facecolor(DARK_BG)
        ax.spines[:].set_color("#333")
        ax.tick_params(colors="#aaa", labelsize=8)
        for lbl in [ax.xaxis.label, ax.yaxis.label, ax.title]:
            lbl.set_color("#eee")

def _save(fig, name):
    p = RES_DIR / name
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"  Saved → {p}")


# 6a. Dataset overview
def viz_dataset(data, H, W):
    ndvi_map   = data[0].reshape(H, W)
    change_map = data[1].reshape(H, W)

    cmap_ndvi   = "RdYlGn"
    cmap_change = mcolors.LinearSegmentedColormap.from_list(
        "ch", ["#2c7bb6", "#ffffbf", "#d7191c"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)
    _style(fig, list(axes))

    im0 = axes[0].imshow(ndvi_map,   cmap=cmap_ndvi,   interpolation="nearest")
    axes[0].set_title("NDVI Rabi — Input Features Source (Band 0)")
    axes[0].axis("off")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.02)
    cb0.ax.tick_params(colors="#aaa")

    im1 = axes[1].imshow(change_map, cmap=cmap_change, interpolation="nearest")
    axes[1].set_title("Change Band — Label Source Only (Band 1)")
    axes[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02)
    cb1.ax.tick_params(colors="#aaa")

    fig.suptitle(
        "Dataset Overview — Chikmagalur, Karnataka\n"
        "Band 0 (features) ←→ Band 1 (label) · No Leakage Architecture",
        fontsize=13, color="#eee")
    plt.tight_layout()
    _save(fig, "01_dataset_overview.png")


# 6b. Actual vs Predicted map
def viz_actual_vs_predicted(data, model, H, W):
    ndvi_2d   = data[0]
    change_2d = data[1]

    r  = ndvi_2d.ravel().astype(np.float32)
    ch = change_2d.ravel().astype(np.float32)
    valid = np.isfinite(r) & np.isfinite(ch)

    # Reconstruct features (Band 0 only)
    r_pos = np.clip(r + 1.0, 1e-6, None)
    spat  = _compute_spatial_features(ndvi_2d)

    X_map = np.column_stack([
        r,
        r ** 2,
        r ** 3,
        np.log(r_pos),
        1.0 / (np.abs(r) + 0.1),
        1.0 / (1.0 + np.exp(-r * 5)),
        spat["Local_Mean_3x3"].ravel(),
        spat["Local_Std_3x3"].ravel(),
        spat["Local_Range_5x5"].ravel(),
        spat["Local_Grad_Mag"].ravel(),
    ]).astype(np.float32)
    X_map = np.nan_to_num(X_map, nan=0.0, posinf=10.0, neginf=-10.0)

    y_prob_flat = np.full(len(r), np.nan, dtype=np.float32)
    y_pred_flat = np.full(len(r), np.nan, dtype=np.float32)
    y_prob_flat[valid] = model.predict_proba(X_map[valid])[:, 1]
    y_pred_flat[valid] = model.predict(X_map[valid]).astype(np.float32)

    threshold = float(np.percentile(np.abs(ch[np.isfinite(ch)]), 75))
    actual_flat = (np.abs(ch) > threshold).astype(np.float32)
    actual_flat[~valid] = np.nan

    prob_map   = y_prob_flat.reshape(H, W)
    pred_map   = y_pred_flat.reshape(H, W)
    actual_map = actual_flat.reshape(H, W)

    binary_cmap = mcolors.ListedColormap([C0, C1])
    prob_cmap   = mcolors.LinearSegmentedColormap.from_list(
        "prob", ["#1a237e", "#ffffbf", "#b71c1c"])
    ndvi_cmap   = "RdYlGn"

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor=DARK_BG)
    axes_flat = axes.ravel().tolist()
    _style(fig, axes_flat)

    im0 = axes_flat[0].imshow(ndvi_2d, cmap=ndvi_cmap, interpolation="nearest")
    axes_flat[0].set_title("📡 Input: NDVI Rabi (Band 0)", fontsize=12)
    axes_flat[0].axis("off")
    cb0 = fig.colorbar(im0, ax=axes_flat[0], fraction=0.04, pad=0.02)
    cb0.ax.tick_params(colors="#aaa"); cb0.set_label("NDVI", color="#aaa")

    im1 = axes_flat[1].imshow(actual_map, cmap=binary_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[1].set_title("✅ Actual: Ground Truth (from Band 1)", fontsize=12)
    axes_flat[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes_flat[1], fraction=0.04, pad=0.02, ticks=[0.25, 0.75])
    cb1.ax.set_yticklabels(["No Change", "Change"], color="#ccc")

    im2 = axes_flat[2].imshow(pred_map, cmap=binary_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[2].set_title("🤖 Predicted: Stacking Ensemble", fontsize=12)
    axes_flat[2].axis("off")
    cb2 = fig.colorbar(im2, ax=axes_flat[2], fraction=0.04, pad=0.02, ticks=[0.25, 0.75])
    cb2.ax.set_yticklabels(["No Change", "Change"], color="#ccc")

    im3 = axes_flat[3].imshow(prob_map, cmap=prob_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[3].set_title("📊 Change Probability P(Change)", fontsize=12)
    axes_flat[3].axis("off")
    cb3 = fig.colorbar(im3, ax=axes_flat[3], fraction=0.04, pad=0.02)
    cb3.ax.tick_params(colors="#aaa"); cb3.set_label("P(Change)", color="#aaa")

    fig.suptitle(
        "CropLand Change Detection — Chikmagalur, Karnataka\n"
        "Leakage-Free: Features from Band 0 Only",
        fontsize=14, color="#eee", y=1.01)
    plt.tight_layout()
    _save(fig, "02_actual_vs_predicted.png")


# 6c. Feature distributions
def viz_features(df: pd.DataFrame):
    sample = df.sample(min(50_000, len(df)), random_state=RANDOM_STATE)
    n_feat = len(FEATURE_NAMES)
    ncols  = 5
    nrows  = (n_feat + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5),
                              facecolor=DARK_BG)
    axes_flat = axes.ravel().tolist()
    _style(fig, axes_flat)

    for i, feat in enumerate(FEATURE_NAMES):
        ax = axes_flat[i]
        for cls, col, lbl in [(0, C0, "No Change"), (1, C1, "Change")]:
            vals = sample[sample["label"] == cls][feat].dropna()
            ax.hist(vals, bins=60, alpha=0.72, color=col, label=lbl,
                    density=True, linewidth=0)
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("Value", fontsize=8)
        ax.grid(alpha=0.1)
        if i == 0:
            ax.legend(fontsize=8, framealpha=0.25, labelcolor="#eee")

    # Hide any unused axes
    for j in range(n_feat, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Feature Distributions by Class Label\n"
                 "(All features derived from Band 0 only — no leakage)",
                 fontsize=13, color="#eee", y=1.01)
    plt.tight_layout()
    _save(fig, "03_feature_distributions.png")


# 6d. Confusion matrix + ROC
def viz_confusion_roc(metrics, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK_BG)
    _style(fig, list(axes))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Change", "Change"],
                yticklabels=["No Change", "Change"],
                ax=axes[0], linewidths=0.5, linecolor="#333",
                annot_kws={"size": 14, "color": "#fff"})
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title("Confusion Matrix")

    fpr, tpr = metrics["fpr"], metrics["tpr"]
    axes[1].plot(fpr, tpr, color="#00d4ff", lw=2.5,
                 label=f"AUC = {metrics['auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], "--", color="#555", lw=1)
    axes[1].fill_between(fpr, tpr, alpha=0.1, color="#00d4ff")
    axes[1].set_xlim([-0.01, 1.01]); axes[1].set_ylim([-0.01, 1.02])
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve — Stacking Ensemble")
    axes[1].legend(loc="lower right", framealpha=0.3, labelcolor="#eee")
    axes[1].grid(alpha=0.15)

    fig.suptitle("Model Evaluation — Leakage-Free Pipeline", fontsize=14, color="#eee")
    plt.tight_layout()
    _save(fig, "04_confusion_roc.png")


# 6e. Metrics bar chart (includes spatial block CV bars)
def viz_metrics_bar(metrics, block_cv):
    names  = ["RMSE", "R²", "AUC", "Accuracy", "F1-Macro", "F1-Binary",
              "BlockCV Acc", "BlockCV F1", "BlockCV AUC"]
    vals   = [metrics["rmse"], metrics["r2"], metrics["auc"],
              metrics["acc"],  metrics["f1_mac"], metrics["f1_bin"],
              block_cv["block_cv_acc_mean"], block_cv["block_cv_f1_mean"],
              block_cv["block_cv_auc_mean"]]
    errs   = [0] * 6 + [
              block_cv["block_cv_acc_std"],
              block_cv["block_cv_f1_std"],
              block_cv["block_cv_auc_std"]]
    colors = ["#FF6B6B", "#4ECDC4", "#00D4FF", "#7B2FFF", "#FFD93D", "#6BCB77",
              "#FF9F43", "#EE5A24", "#0097E6"]

    fig, ax = plt.subplots(figsize=(15, 5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG); ax.spines[:].set_color("#333")
    ax.tick_params(colors="#aaa"); ax.yaxis.label.set_color("#bbb")

    bars = ax.bar(names, vals, color=colors, edgecolor="#111",
                  linewidth=0.6, width=0.6,
                  yerr=errs, error_kw={"ecolor": "#fff", "capsize": 4, "alpha": 0.7})
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f"{v:.3f}", ha="center", va="bottom",
                color="#eee", fontsize=9, fontweight="bold")

    ax.set_ylim(0, max(vals) * 1.22)
    ax.axvline(5.5, color="#555", lw=1, linestyle="--")
    ax.text(5.7, max(vals) * 1.1, "← Spatial CV →",
            color="#aaa", fontsize=8)
    ax.set_title(
        "Stacking Ensemble — Evaluation Metrics\n"
        "(RF + XGBoost + LightGBM → Logistic Regression | Leakage-Free)",
        fontsize=12, color="#eee", pad=12)
    ax.set_ylabel("Score"); ax.grid(axis="y", alpha=0.12)
    plt.tight_layout()
    _save(fig, "05_metrics_summary.png")


# 6f. Feature importance
def viz_importance(model):
    learn = [(n, c) for n, c in model.fitted_base_learners
             if hasattr(c, "feature_importances_")]
    if not learn:
        return

    fig, axes = plt.subplots(1, len(learn), figsize=(8 * len(learn), 6),
                              facecolor=DARK_BG)
    if len(learn) == 1: axes = [axes]
    _style(fig, list(axes))
    pals = ["#00D4FF", "#7B2FFF", "#FFD93D"]

    for ax, col, (name, clf) in zip(axes, pals, learn):
        imp = clf.feature_importances_
        idx = np.argsort(imp)
        ax.barh([FEATURE_NAMES[i] for i in idx], imp[idx],
                color=col, alpha=0.85)
        ax.set_title(f"{name.upper()} — Feature Importance", fontsize=11)
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.15)

    fig.suptitle("Feature Importances — Base Learners\n"
                 "(Spatial features highlighted if they rank high → real spatial signal)",
                 fontsize=13, color="#eee")
    plt.tight_layout()
    _save(fig, "06_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  CropLand Change Detection — Leakage-Free Pipeline  ║")
    logger.info("║  Chikmagalur, Karnataka, India                      ║")
    logger.info("║  Features: Band 0 only · Label: Band 1 only         ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    # 1. Load + features
    df, data, H, W = load_and_extract(downsample=DOWNSAMPLE)

    # 2. Train
    model, X_test, y_test = train(df)

    # 3. Spatial block CV
    block_cv = spatial_block_cv(df)

    # 4. Evaluate
    metrics = evaluate(model, X_test, y_test, block_cv)
    y_pred  = metrics.pop("y_pred")
    y_prob  = metrics.pop("y_prob")

    # 5. Visualizations
    logger.info("=" * 60)
    logger.info("STEP 5 — Generating Visualizations")
    logger.info("=" * 60)
    viz_dataset(data, H, W)
    viz_actual_vs_predicted(data, model, H, W)
    viz_features(df)
    viz_confusion_roc(metrics, y_test, y_pred)
    viz_metrics_bar(metrics, block_cv)
    viz_importance(model)

    logger.info("=" * 60)
    logger.info("✅  PIPELINE COMPLETE — Leakage-Free")
    logger.info(f"   Random-split   Acc={metrics['acc']:.4f}  AUC={metrics['auc']:.4f}  F1={metrics['f1_mac']:.4f}")
    logger.info(f"   Spatial BlockCV Acc={block_cv['block_cv_acc_mean']:.4f}±{block_cv['block_cv_acc_std']:.4f}")
    logger.info(f"   Results → {RES_DIR.resolve()}")
    logger.info("=" * 60)
