"""
fast_pipeline.py
----------------
Downsampled (1/10th resolution) leakage-free pipeline.
Finishes in a few minutes. Produces all evaluation images in results/.

Band layout (chikmagalur_dataset_final.tif):
  Band 0 : NDVI_Rabi   ← ALL features derived from here only
  Band 1 : Change       ← label derived from here only (NEVER a feature)

Features (10 total — Band 0 only):
  Pointwise  : NDVI_Rabi, *_sq, *_cube, *_log, *_inv, *_sigmoid
  Spatial    : Local_Mean_3x3, Local_Std_3x3, Local_Range_5x5, Local_Grad_Mag

Label: |Change| > 75th-percentile(|Change|)  → 1  else 0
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

# ── Paths & Config ─────────────────────────────────────────────────────────────
RASTER       = Path("data/raw/chikmagalur_dataset_final.tif")
PROC_DIR     = Path("data/processed"); PROC_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR    = Path("models");          MODEL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR      = Path("results");         RES_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_FOLDS      = 5
DOWNSAMPLE   = 10        # read every Nth pixel → 1/100 of pixels

DARK_BG = "#0e1117"
C0, C1  = "#2196F3", "#FF5252"  # No Change = blue, Change = red

# All 10 features come from Band 0 ONLY — zero leakage
FEATURE_NAMES = [
    "NDVI_Rabi",           # raw NDVI
    "NDVI_Rabi_sq",        # quadratic
    "NDVI_Rabi_cube",      # cubic
    "NDVI_Rabi_log",       # log(r+1)
    "NDVI_Rabi_inv",       # 1/(|r|+0.1)
    "NDVI_Rabi_sigmoid",   # σ(5r)
    "Local_Mean_3x3",      # spatial mean 3×3
    "Local_Std_3x3",       # spatial std 3×3
    "Local_Range_5x5",     # spatial range 5×5
    "Local_Grad_Mag",      # Sobel gradient magnitude
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  SPATIAL FEATURE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _spatial_features(ndvi_2d: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute pixel-level spatial context from Band 0 (2-D NDVI map).
    All results are float32 [H, W]. Zero leakage — Band 1 never touched.
    """
    r = ndvi_2d.astype(np.float64)

    local_mean  = uniform_filter(r, size=3, mode="reflect")
    local_sq    = uniform_filter(r ** 2, size=3, mode="reflect")
    local_std   = np.sqrt(np.clip(local_sq - local_mean ** 2, 0, None))
    local_max   = generic_filter(r, np.max, size=5, mode="reflect")
    local_min   = generic_filter(r, np.min, size=5, mode="reflect")
    local_range = local_max - local_min
    gx = sobel(r, axis=1, mode="reflect")
    gy = sobel(r, axis=0, mode="reflect")
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    return {
        "Local_Mean_3x3":  local_mean.astype(np.float32),
        "Local_Std_3x3":   local_std.astype(np.float32),
        "Local_Range_5x5": local_range.astype(np.float32),
        "Local_Grad_Mag":  grad_mag.astype(np.float32),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  LOAD & BUILD FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_build() -> tuple[pd.DataFrame, np.ndarray, int, int]:
    """
    Load downsampled raster, build leakage-free feature matrix + labels.
    Returns:  df (pixel features + label + block_id),
              data [2, H, W],  H,  W
    """
    with rasterio.open(RASTER) as src:
        H = src.height // DOWNSAMPLE
        W = src.width  // DOWNSAMPLE
        data = src.read(
            out_shape=(src.count, H, W),
            resampling=Resampling.average
        ).astype(np.float32)

    logger.info(f"Loaded downsampled raster: {data.shape}  ({H}×{W} pixels)")

    ndvi_2d   = data[0]        # Band 0 → features
    change_2d = data[1]        # Band 1 → label only

    # ── Pointwise transforms of Band 0 ────────────────────────────────────────
    r     = ndvi_2d.ravel().astype(np.float32)
    r_pos = np.clip(r + 1.0, 1e-6, None)

    # ── Spatial features from Band 0 ──────────────────────────────────────────
    spat = _spatial_features(ndvi_2d)

    # ── Label from Band 1 only ────────────────────────────────────────────────
    ch = change_2d.ravel().astype(np.float32)

    valid = np.isfinite(r) & np.isfinite(ch)
    def v(a): return a[valid]

    df = pd.DataFrame({
        "NDVI_Rabi":         v(r),
        "NDVI_Rabi_sq":      v(r ** 2),
        "NDVI_Rabi_cube":    v(r ** 3),
        "NDVI_Rabi_log":     v(np.log(r_pos)),
        "NDVI_Rabi_inv":     v(1.0 / (np.abs(r) + 0.1)),
        "NDVI_Rabi_sigmoid": v(1.0 / (1.0 + np.exp(-r * 5))),
        "Local_Mean_3x3":    v(spat["Local_Mean_3x3"].ravel()),
        "Local_Std_3x3":     v(spat["Local_Std_3x3"].ravel()),
        "Local_Range_5x5":   v(spat["Local_Range_5x5"].ravel()),
        "Local_Grad_Mag":    v(spat["Local_Grad_Mag"].ravel()),
    }).astype(np.float32)

    # Label: |Change| > mean + 1.5σ  (Band 1 only)
    # More selective than p75 (~7-15% positive rate); avoids mechanically-separable boundary.
    ch_valid  = v(ch)
    _abs_ch   = np.abs(ch_valid)
    threshold = float(_abs_ch.mean() + 1.5 * _abs_ch.std())
    df["label"]      = (_abs_ch > threshold).astype(np.int32)
    df["raw_change"] = ch_valid

    # Spatial block ID for block-CV (10×10 grid)
    n_blk   = 10
    row_idx = np.where(valid)[0] // W
    col_idx = np.where(valid)[0] %  W
    df["block_id"] = (
        (row_idx // max(H // n_blk, 1)).clip(0, n_blk - 1) * n_blk +
        (col_idx // max(W // n_blk, 1)).clip(0, n_blk - 1)
    ).astype(np.int32)

    logger.info(f"Features built: {df.shape}  change_threshold={threshold:.4f}")
    logger.info(f"  Class 0 (No Change) : {(df['label']==0).sum():,}")
    logger.info(f"  Class 1 (Change)    : {(df['label']==1).sum():,}")
    df.to_csv(PROC_DIR / "features.csv", index=False)
    return df, data, H, W


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  STACKING ENSEMBLE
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
            logger.info(f"    Fold {fold}/{N_FOLDS} done")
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
    def base_proba(self, X):
        return pd.DataFrame(self._l1(X),
                            columns=[f"P_{n}" for n in self.base_learner_names])


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  TRAIN
# ═══════════════════════════════════════════════════════════════════════════════

def train(df: pd.DataFrame):
    X      = df[FEATURE_NAMES].values.astype(np.float32)
    y      = df["label"].values.astype(np.int32)
    blocks = df["block_id"].values

    # ── Spatial block split using GroupShuffleSplit ────────────────────────────
    # Keeps ALL pixels from the same block together (no pixel-level leakage),
    # but randomly assigns blocks so Change pixels appear in every split.
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    trainval_idx, test_idx = next(gss.split(X, y, groups=blocks))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    sub_tr, sub_val = next(gss2.split(
        X[trainval_idx], y[trainval_idx], groups=blocks[trainval_idx]))
    train_idx = trainval_idx[sub_tr]
    val_idx   = trainval_idx[sub_val]

    X_tr,   y_tr   = X[train_idx], y[train_idx]
    X_val,  y_val  = X[val_idx],   y[val_idx]
    X_test, y_test = X[test_idx],  y[test_idx]
    logger.info(f"  Block-aware split →  Train={len(y_tr):,}  "
                f"Val={len(y_val):,}  Test={len(y_test):,}")
    logger.info(f"  Positive-rate  train={y_tr.mean():.3f}  "
                f"val={y_val.mean():.3f}  test={y_test.mean():.3f}")

    model = StackingEnsemble()
    model.fit(X_tr, y_tr)

    y_val_pred = model.predict(X_val)
    logger.info(f"  Val Acc={accuracy_score(y_val, y_val_pred):.4f}  "
                f"F1={f1_score(y_val, y_val_pred, average='macro'):.4f}")

    joblib.dump(model, MODEL_DIR / "stacking_ensemble.pkl")
    np.save(MODEL_DIR / "X_test.npy", X_test)
    np.save(MODEL_DIR / "y_test.npy", y_test)
    return model, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  FEATURE–LABEL CORRELATION DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════════

def diagnose_correlation(df: pd.DataFrame) -> None:
    """
    Print point-biserial correlation of each feature with the binary label.
    |r| > 0.70 suggests the feature is highly predictive — possibly circular.
    """
    from scipy.stats import pointbiserialr
    y = df["label"].values
    logger.info("── Feature–Label Correlation Diagnostics ──────────────────")
    logger.info("  |r| > 0.70 = highly predictive  (possible circular dependency)")
    for feat in FEATURE_NAMES:
        x    = df[feat].fillna(0).values
        r, _ = pointbiserialr(y, x)
        if np.isnan(r):
            logger.info(f"  {feat:25s}  r=   NaN  (constant feature — skipped)")
            continue
        bar  = "█" * int(abs(r) * 30)
        flag = "  ⚠️  CIRCULAR?" if abs(r) > 0.70 else ""
        logger.info(f"  {feat:25s}  r={r:+.4f}  {bar}{flag}")
    logger.info("─" * 55)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  SPATIAL BLOCK CV
# ═══════════════════════════════════════════════════════════════════════════════

def spatial_block_cv(df: pd.DataFrame) -> dict:
    MAX_CV = 150_000
    df_cv  = df.sample(min(MAX_CV, len(df)), random_state=RANDOM_STATE)
    X_cv, y_cv = (df_cv[FEATURE_NAMES].values.astype(np.float32),
                  df_cv["label"].values.astype(np.int32))
    blocks = df_cv["block_id"].values

    gkf = GroupKFold(n_splits=min(10, len(np.unique(blocks))))
    accs, f1s, aucs = [], [], []

    for fold, (tri, vali) in enumerate(gkf.split(X_cv, y_cv, groups=blocks), 1):
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=8, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(X_cv[tri], y_cv[tri])
        yp   = clf.predict(X_cv[vali])
        ypr  = clf.predict_proba(X_cv[vali])[:, 1]
        accs.append(accuracy_score(y_cv[vali], yp))
        f1s.append(f1_score(y_cv[vali], yp, average="macro"))
        aucs.append(auc(*roc_curve(y_cv[vali], ypr)[:2]))
        logger.info(f"  Block Fold {fold:2d}: Acc={accs[-1]:.4f}  "
                    f"F1={f1s[-1]:.4f}  AUC={aucs[-1]:.4f}")

    result = {
        "block_cv_acc_mean": float(np.mean(accs)),
        "block_cv_acc_std":  float(np.std(accs)),
        "block_cv_f1_mean":  float(np.mean(f1s)),
        "block_cv_f1_std":   float(np.std(f1s)),
        "block_cv_auc_mean": float(np.mean(aucs)),
        "block_cv_auc_std":  float(np.std(aucs)),
    }
    logger.info(f"  Spatial BlockCV  Acc={result['block_cv_acc_mean']:.4f}±"
                f"{result['block_cv_acc_std']:.4f}  "
                f"AUC={result['block_cv_auc_mean']:.4f}±{result['block_cv_auc_std']:.4f}")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(model, X_test, y_test, block_cv: dict):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    rmse    = float(np.sqrt(mean_squared_error(y_test, y_prob)))
    r2      = float(r2_score(y_test, y_prob))
    acc     = float(accuracy_score(y_test, y_pred))
    f1_mac  = float(f1_score(y_test, y_pred, average="macro"))
    f1_bin  = float(f1_score(y_test, y_pred, average="binary"))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    logger.info("=" * 55)
    logger.info(f"  RMSE      : {rmse:.6f}")
    logger.info(f"  R²        : {r2:.6f}")
    logger.info(f"  AUC-ROC   : {roc_auc:.4f}")
    logger.info(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    logger.info(f"  F1-Macro  : {f1_mac:.4f}")
    logger.info(f"  F1-Binary : {f1_bin:.4f}")
    logger.info("=" * 55)
    logger.info("\n" + classification_report(y_test, y_pred,
                                             target_names=["No Change", "Change"]))

    pd.DataFrame([{
        "label_strategy": "mean+1.5sigma_abs_change",
        "train_split":    "spatial_block_columns",
        "RMSE": rmse, "R2": r2, "AUC": roc_auc,
        "Accuracy": acc, "F1_Macro": f1_mac, "F1_Binary": f1_bin,
        "Test_Samples": len(y_test),
        **{k: round(v, 4) for k, v in block_cv.items()},
    }]).to_csv(RES_DIR / "metrics_summary.csv", index=False)

    return dict(rmse=rmse, r2=r2, auc=roc_auc, acc=acc,
                f1_mac=f1_mac, f1_bin=f1_bin,
                y_prob=y_prob, y_pred=y_pred, fpr=fpr, tpr=tpr)


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  VISUALIZATIONS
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


# 7a. Dataset overview
def viz_dataset(data, H, W):
    cmap_ndvi   = "RdYlGn"
    cmap_change = mcolors.LinearSegmentedColormap.from_list(
        "ch", ["#2c7bb6", "#ffffbf", "#d7191c"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)
    _style(fig, list(axes))

    im0 = axes[0].imshow(data[0], cmap=cmap_ndvi, interpolation="nearest")
    axes[0].set_title("Band 0: NDVI Rabi (Feature Source)", fontsize=12)
    axes[0].axis("off")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.02)
    cb0.ax.tick_params(colors="#aaa")

    im1 = axes[1].imshow(data[1], cmap=cmap_change, interpolation="nearest")
    axes[1].set_title("Band 1: Change (Label Source Only — Not a Feature)", fontsize=12)
    axes[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02)
    cb1.ax.tick_params(colors="#aaa")

    fig.suptitle(
        "Dataset Overview — Chikmagalur, Karnataka\n"
        "Leakage-Free: Features ← Band 0 only · Label ← Band 1 only",
        fontsize=13, color="#eee")
    plt.tight_layout()
    _save(fig, "01_dataset_overview.png")


# 7b. Actual vs Predicted (4-panel)
def viz_actual_vs_predicted(data, df, model, H, W):
    ndvi_2d   = data[0]
    change_2d = data[1]
    r   = ndvi_2d.ravel().astype(np.float32)
    ch  = change_2d.ravel().astype(np.float32)
    valid = np.isfinite(r) & np.isfinite(ch)

    spat = _spatial_features(ndvi_2d)
    r_pos = np.clip(r + 1.0, 1e-6, None)

    X_map = np.column_stack([
        r, r**2, r**3, np.log(r_pos),
        1.0/(np.abs(r)+0.1), 1.0/(1.0+np.exp(-r*5)),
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

    binary_cmap = mcolors.ListedColormap([C0, C1])
    prob_cmap   = mcolors.LinearSegmentedColormap.from_list(
        "prob", ["#1a237e", "#ffffbf", "#b71c1c"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor=DARK_BG)
    axes_flat  = axes.ravel().tolist()
    _style(fig, axes_flat)

    im0 = axes_flat[0].imshow(ndvi_2d, cmap="RdYlGn", interpolation="nearest")
    axes_flat[0].set_title("📡 Input: NDVI Rabi (Band 0)", fontsize=12)
    axes_flat[0].axis("off")
    cb0 = fig.colorbar(im0, ax=axes_flat[0], fraction=0.04, pad=0.02)
    cb0.set_label("NDVI", color="#aaa"); cb0.ax.tick_params(colors="#aaa")

    im1 = axes_flat[1].imshow(actual_flat.reshape(H, W), cmap=binary_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[1].set_title("✅ Actual: Ground Truth (Band 1 threshold)", fontsize=12)
    axes_flat[1].axis("off")
    cb1 = fig.colorbar(im1, ax=axes_flat[1], fraction=0.04, pad=0.02, ticks=[0.25, 0.75])
    cb1.ax.set_yticklabels(["No Change", "Change"], color="#ccc")

    im2 = axes_flat[2].imshow(y_pred_flat.reshape(H, W), cmap=binary_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[2].set_title("🤖 Predicted: Stacking Ensemble", fontsize=12)
    axes_flat[2].axis("off")
    cb2 = fig.colorbar(im2, ax=axes_flat[2], fraction=0.04, pad=0.02, ticks=[0.25, 0.75])
    cb2.ax.set_yticklabels(["No Change", "Change"], color="#ccc")

    im3 = axes_flat[3].imshow(y_prob_flat.reshape(H, W), cmap=prob_cmap,
                               vmin=0, vmax=1, interpolation="nearest")
    axes_flat[3].set_title("📊 Change Probability P(Change)", fontsize=12)
    axes_flat[3].axis("off")
    cb3 = fig.colorbar(im3, ax=axes_flat[3], fraction=0.04, pad=0.02)
    cb3.set_label("P(Change)", color="#aaa"); cb3.ax.tick_params(colors="#aaa")

    fig.suptitle(
        "CropLand Change Detection — Chikmagalur\n"
        "Leakage-Free Features (Band 0 only) → Binary Change Map",
        fontsize=14, color="#eee", y=1.01)
    plt.tight_layout()
    _save(fig, "02_actual_vs_predicted.png")


# 7c. Feature distributions
def viz_features(df: pd.DataFrame):
    sample = df.sample(min(50_000, len(df)), random_state=RANDOM_STATE)
    nf     = len(FEATURE_NAMES)
    ncols  = 5
    nrows  = (nf + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 3.5, nrows * 3.2), facecolor=DARK_BG)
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

    for j in range(nf, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Feature Distributions by Class Label\n"
                 "(Band 0 transforms + spatial window features)",
                 fontsize=13, color="#eee", y=1.01)
    plt.tight_layout()
    _save(fig, "03_feature_distributions.png")


# 7d. Confusion matrix + ROC
def viz_confusion_roc(metrics, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK_BG)
    _style(fig, list(axes))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Change", "Change"],
                yticklabels=["No Change", "Change"],
                ax=axes[0], linewidths=0.5, linecolor="#333",
                annot_kws={"size": 14, "color": "#fff"})
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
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

    fig.suptitle("Model Evaluation — Leakage-Free Fast Pipeline",
                 fontsize=14, color="#eee")
    plt.tight_layout()
    _save(fig, "04_confusion_roc.png")


# 7e. Metrics bar chart (with block CV)
def viz_metrics_bar(metrics, block_cv):
    names  = ["RMSE", "R²", "AUC", "Accuracy", "F1-Macro", "F1-Binary",
              "BlockCV\nAcc", "BlockCV\nF1", "BlockCV\nAUC"]
    vals   = [metrics["rmse"], metrics["r2"], metrics["auc"],
              metrics["acc"],  metrics["f1_mac"], metrics["f1_bin"],
              block_cv["block_cv_acc_mean"],
              block_cv["block_cv_f1_mean"],
              block_cv["block_cv_auc_mean"]]
    errs   = [0]*6 + [
              block_cv["block_cv_acc_std"],
              block_cv["block_cv_f1_std"],
              block_cv["block_cv_auc_std"]]
    colors = ["#FF6B6B","#4ECDC4","#00D4FF","#7B2FFF","#FFD93D","#6BCB77",
              "#FF9F43","#EE5A24","#0097E6"]

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG); ax.spines[:].set_color("#333")
    ax.tick_params(colors="#aaa"); ax.yaxis.label.set_color("#bbb")

    bars = ax.bar(names, vals, color=colors, edgecolor="#111",
                  linewidth=0.6, width=0.6,
                  yerr=errs, error_kw={"ecolor":"#fff","capsize":4,"alpha":0.7})
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015,
                f"{v:.3f}", ha="center", va="bottom",
                color="#eee", fontsize=9, fontweight="bold")

    ax.set_ylim(0, max(vals) * 1.22)
    ax.axvline(5.5, color="#555", lw=1, linestyle="--")
    ax.text(5.65, max(vals)*1.12, "← Spatial Block CV →", color="#aaa", fontsize=8)
    ax.set_title(
        "Stacking Ensemble — Evaluation Metrics (Leakage-Free)\n"
        "RF + XGBoost + LightGBM → Logistic Regression",
        fontsize=12, color="#eee", pad=12)
    ax.set_ylabel("Score"); ax.grid(axis="y", alpha=0.12)
    plt.tight_layout()
    _save(fig, "05_metrics_summary.png")


# 7f. Feature importance
def viz_importance(model):
    learn = [(n, c) for n, c in model.fitted_base_learners
             if hasattr(c, "feature_importances_")]
    if not learn: return

    fig, axes = plt.subplots(1, len(learn), figsize=(8*len(learn), 6),
                              facecolor=DARK_BG)
    if len(learn) == 1: axes = [axes]
    _style(fig, list(axes))
    pals = ["#00D4FF", "#7B2FFF", "#FFD93D"]

    for ax, col, (name, clf) in zip(axes, pals, learn):
        imp = clf.feature_importances_
        idx = np.argsort(imp)
        ax.barh([FEATURE_NAMES[i] for i in idx], imp[idx], color=col, alpha=0.85)
        ax.set_title(f"{name.upper()} — Feature Importance", fontsize=11)
        ax.set_xlabel("Importance"); ax.grid(axis="x", alpha=0.15)

    fig.suptitle("Feature Importances — Base Learners\n"
                 "(Spatial features in lower half — real spatial signal)",
                 fontsize=13, color="#eee")
    plt.tight_layout()
    _save(fig, "06_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  CropLand Change Detection — Fast Pipeline       ║")
    logger.info("║  Chikmagalur, Karnataka — Leakage-Free           ║")
    logger.info("║  Downsampled 1/10th resolution                   ║")
    logger.info("╚══════════════════════════════════════════════════╝")

    logger.info("STEP 1 — Load raster + build features …")
    df, data, H, W = load_and_build()

    logger.info("STEP 1b — Feature–label correlation diagnostics …")
    diagnose_correlation(df)

    logger.info("STEP 2 — Training stacking ensemble …")
    model, X_test, y_test = train(df)

    logger.info("STEP 3 — Spatial block cross-validation …")
    block_cv = spatial_block_cv(df)

    logger.info("STEP 4 — Held-out test evaluation …")
    metrics = evaluate(model, X_test, y_test, block_cv)
    y_pred  = metrics.pop("y_pred")
    y_prob  = metrics.pop("y_prob")

    logger.info("STEP 5 — Visualizations …")
    viz_dataset(data, H, W)
    viz_actual_vs_predicted(data, df, model, H, W)
    viz_features(df)
    viz_confusion_roc(metrics, y_test, y_pred)
    viz_metrics_bar(metrics, block_cv)
    viz_importance(model)

    logger.info("=" * 55)
    logger.info("✅  PIPELINE COMPLETE — Leakage-Free")
    logger.info(f"   Random split    Acc={metrics['acc']:.4f}  "
                f"AUC={metrics['auc']:.4f}  F1={metrics['f1_mac']:.4f}")
    logger.info(f"   Spatial BlockCV Acc={block_cv['block_cv_acc_mean']:.4f}±"
                f"{block_cv['block_cv_acc_std']:.4f}")
    logger.info(f"   Results → {RES_DIR.resolve()}")
    logger.info("=" * 55)
