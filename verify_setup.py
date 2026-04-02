"""
verify_setup.py
---------------
Quick environment & data check before running any pipeline.
Run from the project root:
    python verify_setup.py

Checks:
  1. Required Python packages are importable + version printed
  2. RASTER file exists and is readable with rasterio
  3. Band layout is probed and printed
  4. scipy spatial filters work on a tiny test array
  5. CUDA / GPU availability for XGBoost / LightGBM (optional)
"""

import sys
from pathlib import Path

OK = "  ✅"
FAIL = "  ❌"
WARN = "  ⚠️ "
SEP  = "─" * 55

RASTER = Path("data/raw/chikmagalur_dataset_final.tif")
MODEL  = Path("models/stacking_ensemble.pkl")

def hdr(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

# ── 1. Package imports ───────────────────────────────────────────────────────
hdr("1. Package Imports")
required = {
    "numpy":        "np",
    "pandas":       "pd",
    "scipy":        None,
    "rasterio":     None,
    "sklearn":      None,
    "xgboost":      None,
    "lightgbm":     None,
    "matplotlib":   None,
    "seaborn":      None,
    "joblib":       None,
    "loguru":       None,
}
all_ok = True
for pkg, alias in required.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "?")
        print(f"{OK}  {pkg:<18} {ver}")
    except ImportError:
        print(f"{FAIL}  {pkg:<18} NOT FOUND — run: pip install {pkg}")
        all_ok = False

if not all_ok:
    print(f"\n{FAIL}  Some packages are missing. Run:  pip install -r requirements.txt")
    sys.exit(1)
else:
    print(f"\n{OK}  All packages importable.")

# ── 2. Raster file check ─────────────────────────────────────────────────────
hdr("2. Raster Data File")
if not RASTER.exists():
    print(f"{FAIL}  {RASTER} not found.")
    print(f"       Place chikmagalur_dataset_final.tif in data/raw/")
    sys.exit(1)

size_mb = RASTER.stat().st_size / 1e6
print(f"{OK}  Found: {RASTER}  ({size_mb:.1f} MB)")

# ── 3. Band probe ─────────────────────────────────────────────────────────────
hdr("3. Raster Band Layout")
import rasterio
with rasterio.open(RASTER) as src:
    print(f"{OK}  Bands       : {src.count}")
    print(f"{OK}  Size        : {src.width} × {src.height} px")
    print(f"{OK}  CRS         : {src.crs}")
    print(f"{OK}  Dtype       : {src.dtypes}")
    print(f"{OK}  NoData      : {src.nodata}")
    for i, desc in enumerate(src.descriptions, 1):
        tag = "FEATURES" if i == 1 else "LABEL ONLY"
        print(f"    Band {i}: {desc or '(no description)'}  ← {tag}")
    if src.count != 2:
        print(f"{WARN}  Expected 2 bands, found {src.count}. "
              "Pipeline assumes Band 0=NDVI_Rabi, Band 1=Change.")

# ── 4. Scipy spatial filter test ─────────────────────────────────────────────
hdr("4. Scipy Spatial Filters")
import numpy as np
from scipy.ndimage import uniform_filter, generic_filter, sobel

test = np.random.rand(20, 20).astype(np.float32)
try:
    lm = uniform_filter(test.astype(np.float64), size=3, mode="reflect")
    ls = np.sqrt(np.clip(
        uniform_filter(test.astype(np.float64)**2, 3, mode="reflect") - lm**2, 0, None))
    lr = (generic_filter(test.astype(np.float64), np.max, 5, mode="reflect") -
          generic_filter(test.astype(np.float64), np.min, 5, mode="reflect"))
    gm = np.sqrt(sobel(test.astype(np.float64), 1, mode="reflect")**2 +
                 sobel(test.astype(np.float64), 0, mode="reflect")**2)
    print(f"{OK}  uniform_filter (3×3 mean) — shape: {lm.shape}")
    print(f"{OK}  local std (3×3)            — shape: {ls.shape}")
    print(f"{OK}  generic_filter (5×5 range) — shape: {lr.shape}")
    print(f"{OK}  Sobel gradient magnitude   — shape: {gm.shape}")
except Exception as e:
    print(f"{FAIL}  scipy spatial filters failed: {e}")
    sys.exit(1)

# ── 5. Model file check ───────────────────────────────────────────────────────
hdr("5. Saved Model")
if MODEL.exists():
    size_kb = MODEL.stat().st_size / 1e3
    try:
        import joblib
        model = joblib.load(MODEL)
        print(f"{OK}  Loaded: {MODEL}  ({size_kb:.0f} KB)")
        print(f"       Type: {type(model).__name__}")
        if hasattr(model, "fitted_base_learners"):
            for name, clf in model.fitted_base_learners:
                print(f"       Base learner: {name} ({type(clf).__name__})")
    except Exception as e:
        print(f"{WARN}  Model file exists but failed to load: {e}")
else:
    print(f"{WARN}  No saved model at {MODEL}.")
    print(f"       Run the pipeline first:  python src/fast_pipeline.py")

# ── 6. GPU check (optional) ──────────────────────────────────────────────────
hdr("6. GPU / CUDA (optional)")
try:
    import xgboost as xgb
    dm = xgb.DMatrix(np.ones((2, 2)))
    bst = xgb.train({"tree_method": "gpu_hist", "n_estimators": 1}, dm,
                    num_boost_round=1, verbose_eval=False)
    print(f"{OK}  XGBoost GPU (gpu_hist) available")
except Exception:
    print(f"{WARN}  XGBoost GPU not available — will use CPU (tree_method='hist'). OK for this project.")

try:
    import lightgbm as lgb
    ds = lgb.Dataset(np.ones((2, 2)), label=[0, 1])
    lgb.train({"device": "gpu", "num_leaves": 4, "verbose": -1}, ds, num_boost_round=1)
    print(f"{OK}  LightGBM GPU available")
except Exception:
    print(f"{WARN}  LightGBM GPU not available — will use CPU. OK for this project.")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  ✅  Setup verification complete!")
print(f"  Run the pipeline with:")
print(f"      python src/fast_pipeline.py")
print(f"  (Full-resolution:  python src/run_adapted_pipeline.py)")
print(SEP)
