"""
model_training.py
-----------------
Trains a two-layer stacking ensemble:

  LAYER 1 — Base Learners (5-Fold Out-Of-Fold)
  ─────────────────────────────────────────────
   Random Forest  ┐
   XGBoost        ├── OOF probability columns → meta-feature matrix
   LightGBM       ┘

  LAYER 2 — Meta Model
  ─────────────────────
   Logistic Regression  →  Change / No Change

Input features (14 columns):
  NDVI_Kharif,  NDVI_Rabi,   NDVI_Change,
  EVI_Kharif,   EVI_Rabi,
  SAVI_Kharif,  SAVI_Rabi,
  RVI_Kharif,
  NDWI_Kharif,  NDWI_Rabi,
  MNDWI_Change,
  BSI_Kharif,   BSI_Rabi,    BSI_Change

Usage:
    python src/model_training.py
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from loguru import logger

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from feature_engineering import build_feature_matrix, FEATURE_NAMES

# ── Paths & Seeds ─────────────────────────────────────────────────────────────
RANDOM_STATE   = 42
N_FOLDS        = 5
MODEL_DIR      = Path("models")
PROCESSED_DIR  = Path("data/processed")

# ── Hyperparameters ───────────────────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators   = 300,
    max_depth      = 12,
    min_samples_leaf = 4,
    max_features   = "sqrt",
    class_weight   = "balanced",
    n_jobs         = -1,
    random_state   = RANDOM_STATE,
)

XGB_PARAMS = dict(
    n_estimators   = 300,
    max_depth      = 6,
    learning_rate  = 0.05,
    subsample      = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 5,
    scale_pos_weight = 1,          # adjust if class imbalance is severe
    eval_metric    = "logloss",
    use_label_encoder = False,
    n_jobs         = -1,
    random_state   = RANDOM_STATE,
)

LGB_PARAMS = dict(
    n_estimators   = 300,
    max_depth      = 8,
    learning_rate  = 0.05,
    num_leaves     = 63,
    subsample      = 0.8,
    colsample_bytree = 0.8,
    min_child_samples = 10,
    class_weight   = "balanced",
    n_jobs         = -1,
    random_state   = RANDOM_STATE,
    verbose        = -1,
)

META_PARAMS = dict(
    C            = 1.0,
    max_iter     = 1000,
    solver       = "lbfgs",
    random_state = RANDOM_STATE,
)


# ── Stacking Ensemble ──────────────────────────────────────────────────────────

class StackingEnsemble:
    """
    Two-layer stacking classifier.

    Layer 1 base learners are trained with k-fold OOF stacking so the
    meta-model never sees training data directly.  After OOF generation
    all base learners are re-fitted on the full training set.

    Attributes:
        feature_names : list of feature column names (for diagnostics)
        base_learner_names : ["rf", "xgb", "lgb"]
    """

    feature_names       = FEATURE_NAMES
    base_learner_names  = ["rf", "xgb", "lgb"]

    def __init__(
        self,
        rf_params:   dict = RF_PARAMS,
        xgb_params:  dict = XGB_PARAMS,
        lgb_params:  dict = LGB_PARAMS,
        meta_params: dict = META_PARAMS,
        n_folds:     int  = N_FOLDS,
    ):
        self.n_folds    = n_folds
        self._rf_params = rf_params
        self._xgb_params = xgb_params
        self._lgb_params = lgb_params
        self._meta_params = meta_params

        self._reset_learners()

    def _reset_learners(self):
        self.base_learners = [
            ("rf",  RandomForestClassifier(**self._rf_params)),
            ("xgb", XGBClassifier(**self._xgb_params)),
            ("lgb", LGBMClassifier(**self._lgb_params)),
        ]
        self.meta_model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr",     LogisticRegression(**self._meta_params)),
        ])
        self.fitted_base_learners: list = []

    # ── Layer 1: OOF predictions ──────────────────────────────────────────────

    def _generate_oof(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Generate OOF probability matrix [n_samples, n_base_learners]."""
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=RANDOM_STATE)
        oof = np.zeros((len(X), len(self.base_learners)), dtype=np.float32)

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr,  X_val = X[tr_idx], X[val_idx]
            y_tr         = y[tr_idx]

            for col, (name, clf) in enumerate(self.base_learners):
                clf.fit(X_tr, y_tr)
                oof[val_idx, col] = clf.predict_proba(X_val)[:, 1]

            pos_rate = y[val_idx].mean()
            logger.info(f"  Fold {fold}/{self.n_folds}  val_size={len(val_idx):,}  "
                        f"pos_rate={pos_rate:.3f}")

        return oof

    # ── Full .fit() ────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StackingEnsemble":
        """
        1. Generate OOF probabilities for all base learners.
        2. Re-fit each base learner on the full training set.
        3. Fit the meta-model on OOF probabilities.
        """
        self._reset_learners()      # fresh estimators each call

        logger.info("=" * 55)
        logger.info("LAYER 1 — OOF generation")
        logger.info("=" * 55)
        oof = self._generate_oof(X, y)

        logger.info("=" * 55)
        logger.info("LAYER 1 — Re-fitting base learners on full train set")
        logger.info("=" * 55)
        self.fitted_base_learners = []
        for name, clf in self.base_learners:
            clf.fit(X, y)
            self.fitted_base_learners.append((name, clf))
            logger.info(f"  {name.upper()} — done")

        logger.info("=" * 55)
        logger.info("LAYER 2 — Training meta-model (Logistic Regression)")
        logger.info("=" * 55)
        self.meta_model.fit(oof, y)
        lr = self.meta_model.named_steps["lr"]
        logger.info(f"  Meta coefs (rf, xgb, lgb): {lr.coef_[0].round(3)}")

        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def _layer1_proba(self, X: np.ndarray) -> np.ndarray:
        """Stack base learner P(change) columns → [n, 3]."""
        return np.column_stack([
            clf.predict_proba(X)[:, 1]
            for _, clf in self.fitted_base_learners
        ]).astype(np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return [n, 2] meta-model probability estimates."""
        return self.meta_model.predict_proba(self._layer1_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class labels (0=No Change, 1=Change)."""
        return self.meta_model.predict(self._layer1_proba(X))

    def base_proba_report(self, X: np.ndarray) -> pd.DataFrame:
        """Return individual base learner probabilities — useful for diagnostics."""
        l1 = self._layer1_proba(X)
        return pd.DataFrame(l1, columns=[f"P_change_{n}" for n in self.base_learner_names])


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_processed_csv(processed_dir: str | Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load all CSVs from data/processed/ and concatenate."""
    files = sorted(Path(processed_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in '{processed_dir}'.\n"
            "Run feature_engineering.py first:\n"
            "  python src/feature_engineering.py --extract"
        )
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    logger.info(f"Loaded {len(files)} CSV(s)  →  {df.shape[0]:,} samples, {df.shape[1]} cols")
    return df


# ── Train & Save ──────────────────────────────────────────────────────────────

def train_and_save(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_dir: str | Path = MODEL_DIR,
    filename: str = "stacking_ensemble.pkl",
) -> StackingEnsemble:
    """Fit and persist the StackingEnsemble."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = StackingEnsemble()
    model.fit(X_train, y_train)
    out_path = Path(model_dir) / filename
    joblib.dump(model, out_path)
    logger.info(f"Model saved → {out_path}")
    return model


def load_model(path: str | Path = MODEL_DIR / "stacking_ensemble.pkl") -> StackingEnsemble:
    """Load a saved StackingEnsemble."""
    model = joblib.load(path)
    logger.info(f"Model loaded ← {path}")
    return model


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)

    logger.info("Loading feature data …")
    df = load_processed_csv()
    X, y = build_feature_matrix(df)

    if y is None:
        raise ValueError(
            "No 'label' column found!\n"
            "Either include a label band in BAND_CFG, or add a 'label' column to your CSV."
        )

    logger.info(f"Dataset  X={X.shape}  classes={np.bincount(y)}")

    # 70 / 15 / 15 split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE
    )
    logger.info(f"Splits  train={len(y_tr):,}  val={len(y_val):,}  test={len(y_test):,}")

    model = train_and_save(X_tr, y_tr)

    # Quick validation check
    from sklearn.metrics import accuracy_score, f1_score
    y_val_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_val_pred)
    f1  = f1_score(y_val, y_val_pred, average="macro")
    logger.info(f"Validation  Accuracy={acc:.4f}  F1-Macro={f1:.4f}")

    # Save splits for evaluation
    np.save(MODEL_DIR / "X_test.npy",  X_test)
    np.save(MODEL_DIR / "y_test.npy",  y_test)
    logger.info("Test arrays saved → models/X_test.npy, models/y_test.npy")
