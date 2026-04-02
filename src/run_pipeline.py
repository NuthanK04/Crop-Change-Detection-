"""
run_pipeline.py
---------------
Single entry point for the full CropLand Change Detection pipeline.

Steps:
  1. PROBE   — inspect raster band layout (edit BAND_CFG if needed)
  2. EXTRACT — compute 14 features, save data/processed/features.csv
  3. TRAIN   — fit stacking ensemble, save models/stacking_ensemble.pkl
  4. EVAL    — compute RMSE, R², AUC, F1; save results/

Usage examples:
    python src/run_pipeline.py --step probe
    python src/run_pipeline.py --step extract
    python src/run_pipeline.py --step train
    python src/run_pipeline.py --step eval
    python src/run_pipeline.py --all          ← run everything
"""

import argparse
import sys
from pathlib import Path
from loguru import logger

# ── Paths ────────────────────────────────────────────────────────────────────
RASTER_PATH   = Path("data/raw/chikmagalur_dataset_final.tif")
FEATURES_CSV  = Path("data/processed/features.csv")
MODEL_PATH    = Path("models/stacking_ensemble.pkl")
X_TEST_PATH   = Path("models/X_test.npy")
Y_TEST_PATH   = Path("models/y_test.npy")


# ── Steps ─────────────────────────────────────────────────────────────────────

def step_probe():
    """Print raster band metadata so you can configure BAND_CFG."""
    logger.info("=" * 55)
    logger.info("STEP 1 — Raster Band Probe")
    logger.info("=" * 55)
    from preprocessing import probe_raster
    if not RASTER_PATH.exists():
        logger.error(f"Raster not found: {RASTER_PATH}")
        sys.exit(1)
    probe_raster(RASTER_PATH)
    logger.info("")
    logger.info("▶  Check the band descriptions above.")
    logger.info("▶  Edit BAND_CFG in src/feature_engineering.py to match.")
    logger.info("▶  Then run:  python src/run_pipeline.py --step extract")


def step_extract():
    """Extract 14-feature matrix from raster → data/processed/features.csv."""
    logger.info("=" * 55)
    logger.info("STEP 2 — Feature Extraction  (14 features)")
    logger.info("=" * 55)
    from feature_engineering import raster_to_feature_csv, BAND_CFG
    if not RASTER_PATH.exists():
        logger.error(f"Raster not found: {RASTER_PATH}")
        sys.exit(1)
    df = raster_to_feature_csv(RASTER_PATH, output_csv=FEATURES_CSV, band_cfg=BAND_CFG)
    logger.info(f"Done — {len(df):,} pixels  ×  {df.shape[1]} columns")
    logger.info(f"       {FEATURES_CSV}")


def step_train():
    """Train stacking ensemble on features.csv → models/stacking_ensemble.pkl."""
    logger.info("=" * 55)
    logger.info("STEP 3 — Model Training")
    logger.info("=" * 55)
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from model_training import load_processed_csv, train_and_save, load_model
    from feature_engineering import build_feature_matrix

    if not FEATURES_CSV.exists():
        logger.error(f"Feature CSV not found: {FEATURES_CSV}\nRun:  python src/run_pipeline.py --step extract")
        sys.exit(1)

    RANDOM_STATE = 42
    df = load_processed_csv("data/processed")
    X, y = build_feature_matrix(df)

    if y is None:
        logger.error(
            "No 'label' column in the feature CSV.\n"
            "Either set BAND_CFG['label'] to the label band index,\n"
            "or manually add a 'label' column to data/processed/features.csv."
        )
        sys.exit(1)

    logger.info(f"Dataset  X={X.shape}  classes={dict(enumerate(map(int, __import__('numpy').bincount(y))))}")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)
    logger.info(f"Splits   train={len(y_tr):,}  val={len(y_val):,}  test={len(y_test):,}")

    model = train_and_save(X_tr, y_tr)

    y_val_pred = model.predict(X_val)
    logger.info(f"Val Accuracy={accuracy_score(y_val, y_val_pred):.4f}  F1-Macro={f1_score(y_val, y_val_pred, average='macro'):.4f}")

    Path("models").mkdir(parents=True, exist_ok=True)
    np.save(X_TEST_PATH, X_test)
    np.save(Y_TEST_PATH, y_test)
    logger.info(f"Test arrays saved.")


def step_eval():
    """Evaluate model on held-out test set → results/."""
    logger.info("=" * 55)
    logger.info("STEP 4 — Evaluation")
    logger.info("=" * 55)
    from model_evaluation import evaluate

    for p in [MODEL_PATH, X_TEST_PATH, Y_TEST_PATH]:
        if not p.exists():
            logger.error(f"Missing: {p}\nRun training first:  python src/run_pipeline.py --step train")
            sys.exit(1)

    results = evaluate(MODEL_PATH, X_TEST_PATH, Y_TEST_PATH)
    logger.info(f"Results saved to results/")
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

STEPS = {
    "probe":   step_probe,
    "extract": step_extract,
    "train":   step_train,
    "eval":    step_eval,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CropLand Change Detection — Pipeline Runner"
    )
    parser.add_argument("--step", choices=list(STEPS), help="Run a single step")
    parser.add_argument("--all",  action="store_true",  help="Run all steps in order")
    args = parser.parse_args()

    if args.all:
        for name, fn in STEPS.items():
            logger.info(f"\n{'─'*55}\nRunning: {name.upper()}\n{'─'*55}")
            fn()
    elif args.step:
        STEPS[args.step]()
    else:
        parser.print_help()
