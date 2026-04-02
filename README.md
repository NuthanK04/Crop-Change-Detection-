# 🌾 CropLand Change Detection

**Location:** Chikmagalur, Karnataka, India  
A machine learning pipeline that detects **cropland changes** between Kharif and Rabi seasons using multi-temporal satellite NDVI imagery and a stacking ensemble classifier.

---

## 📁 Project Structure

```
CropLand Change Detection/
├── data/
│   ├── raw/                        # chikmagalur_dataset_final.tif (2-band GeoTIFF)
│   └── processed/                  # features.csv — pixel feature matrix
├── models/
│   ├── stacking_ensemble.pkl       # Trained stacking ensemble
│   ├── X_test.npy                  # Held-out test features
│   └── y_test.npy                  # Held-out test labels
├── notebooks/
│   └── eda_cropland_change.ipynb   # Interactive EDA + evaluation
├── results/
│   ├── metrics_summary.csv         # All evaluation metrics + spatial block CV
│   ├── 01_dataset_overview.png     # NDVI Rabi & Change maps (raw bands)
│   ├── 02_actual_vs_predicted.png  # 4-panel: input, ground truth, pred, prob
│   ├── 03_feature_distributions.png
│   ├── 04_confusion_roc.png
│   ├── 05_metrics_summary.png      # Includes spatial block CV bars
│   └── 06_feature_importance.png
└── src/
    ├── preprocessing.py            # Raster I/O + spectral index helpers
    ├── feature_engineering.py      # (legacy) full 14-feature extractor
    ├── model_training.py           # (legacy) standalone trainer
    ├── model_evaluation.py         # (legacy) evaluation helpers
    ├── fast_pipeline.py            # ⚡ Fast end-to-end pipeline (downsampled 1/10th)
    └── run_adapted_pipeline.py     # 🔬 Full-resolution leakage-free pipeline
```

---

## 🧠 Model Architecture (Leakage-Free)

```
INPUT RASTER  chikmagalur_dataset_final.tif
  Band 0 : NDVI_Rabi   → FEATURES (10 total)
  Band 1 : Change       → LABEL only (never a feature)
                ↓
FEATURE ENGINEERING  (Band 0 only — zero leakage)
  Pointwise transforms:
    NDVI_Rabi · _sq · _cube · _log · _inv · _sigmoid
  Spatial context (scipy.ndimage):
    Local_Mean_3x3  · Local_Std_3x3
    Local_Range_5x5 · Local_Grad_Mag (Sobel)
                ↓
LABEL CREATION  (Band 1 only)
    1 = Change   (|Change| > 75th-percentile of |Change|)
    0 = No Change
                ↓
LAYER 1 — Base Learners  (5-Fold OOF Stacking)
  ┌─ Random Forest   200 trees, max_depth=10, class_weight=balanced
  ├─ XGBoost         200 estimators, lr=0.05, subsample=0.8
  └─ LightGBM        200 estimators, lr=0.05, num_leaves=63
                ↓   OOF probabilities [N × 3]
LAYER 2 — Meta Model
  StandardScaler → Logistic Regression
                ↓
OUTPUT:  Change / No Change  +  P(Change)
```

---

## 📊 Features

| # | Feature | Source | Type |
|---|---------|--------|------|
| 1 | `NDVI_Rabi` | Band 0 | Raw NDVI |
| 2 | `NDVI_Rabi_sq` | Band 0 | Quadratic |
| 3 | `NDVI_Rabi_cube` | Band 0 | Cubic |
| 4 | `NDVI_Rabi_log` | Band 0 | log(r+1) |
| 5 | `NDVI_Rabi_inv` | Band 0 | 1/(|r|+0.1) |
| 6 | `NDVI_Rabi_sigmoid` | Band 0 | σ(5r) |
| 7 | `Local_Mean_3x3` | Band 0 | Spatial mean, 3×3 window |
| 8 | `Local_Std_3x3` | Band 0 | Spatial texture, 3×3 window |
| 9 | `Local_Range_5x5` | Band 0 | Spatial contrast, 5×5 window |
| 10 | `Local_Grad_Mag` | Band 0 | Sobel gradient magnitude |

> ⚠️ **Zero Leakage**: All features come exclusively from **Band 0 (NDVI_Rabi)**. Band 1 (Change) is used **only** as the label source.

---

## 📈 Evaluation

Two validation strategies are used:

| Strategy | Description |
|----------|-------------|
| **Spatial Block Split** | `GroupShuffleSplit` on 100 spatial blocks — 60% train, 20% val, 20% test. Whole blocks move together (no pixel-level leakage). |
| **Spatial Block CV** | 10×10 grid, GroupKFold leave-one-block-out (avoids spatial autocorrelation bias) |

### 📊 Results (Leakage-Free, Spatially Validated)

| Metric | Score | Notes |
|--------|-------|-------|
| **AUC-ROC** | 0.846 | Good discrimination |
| **Accuracy** | 87.6% | Pixel-level |
| **F1-Macro** | 0.713 | Handles class imbalance |
| **F1-Binary** (Change class) | 0.496 | Expected for ~11% minority class |
| **RMSE** | 0.296 | On P(Change) vs. true labels |
| **R²** | 0.144 | Variance explained |
| **Block CV Accuracy** | 0.865 ± 0.064 | Spatially unbiased |
| **Block CV AUC** | 0.949 ± 0.041 | Spatially unbiased |

> ⚠️ **Label definition**: `|Change| > μ + 1.5σ` of the absolute change band — approximately 10.9% of pixels labeled as Change. This is a more selective and realistic threshold than a simple percentile cut.

Metrics reported:

| Metric | Description |
|--------|-------------|
| **RMSE** | Error on predicted P(Change) vs. true labels |
| **R²** | Variance explained by predicted probabilities |
| **AUC-ROC** | Discrimination ability (0.5 = random, 1.0 = perfect) |
| **Accuracy** | Overall pixel-level classification correctness |
| **F1-Macro** | Class-balanced F1 (handles ~89/11 class imbalance) |
| **F1-Binary** | Change-class-specific F1 |
| **BlockCV Acc/F1/AUC** | Spatially unbiased estimates (mean ± std) |

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the fast pipeline (downsampled 1/10th — finishes in ~10 min)
python src/fast_pipeline.py

# 3. (Optional) Run full-resolution pipeline (~15–30 min)
python src/run_adapted_pipeline.py
```

Both scripts are run from the **project root** (not from inside `src/`).

### Step-by-step (legacy)
```bash
python src/preprocessing.py          # probe raster band layout
python src/feature_engineering.py   # → data/processed/features.csv
```

---

## 🗂️ Data

The pipeline expects a single 2-band GeoTIFF at:
```
data/raw/chikmagalur_dataset_final.tif
```

| Band | Name | Role |
|------|------|------|
| 0 (index) | NDVI_Rabi | Feature source (continuous float32) |
| 1 (index) | Change | Label source (continuous change magnitude) |

**Probe your raster:**
```bash
python src/preprocessing.py
```

---

## ⚙️ Configuration

Edit constants at the top of either pipeline file:

```python
DOWNSAMPLE   = 10       # 10 → 1/100 pixels kept; set to 1 for full resolution
N_FOLDS      = 5        # OOF folds for stacking
RANDOM_STATE = 42
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data manipulation |
| `scipy` | Spatial filtering (uniform_filter, sobel, generic_filter) |
| `rasterio` | GeoTIFF I/O with downsampling |
| `scikit-learn` | RF, LogReg, CV splits |
| `xgboost`, `lightgbm` | Gradient boosting base learners |
| `matplotlib`, `seaborn` | Visualizations (dark theme) |
| `joblib` | Model serialization |
| `loguru` | Structured logging |
