"""Configuration constants for the 5-day-ahead rain forecasting pipeline.

Everything downstream reads from here. Keep this file flat and importable
(no expensive computation at import time).
"""
from __future__ import annotations
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FORECASTS_DIR: Path = REPORTS_DIR / "forecasts"
DATA_PATH: Path = DATA_DIR / "weatherAUS2.csv"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FORECASTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
DATE_COL: str = "Date"
LOCATION_COL: str = "Location"
TARGET_COL: str = "Rainfall"

# Per Australian Bureau of Meteorology: a day with >=1.0 mm rainfall is "rain".
RAIN_THRESHOLD_MM: float = 1.0

# Bounded-missingness covariates we feed to the model as historical exogenous
# features. Excludes Evaporation/Sunshine/Cloud9am/Cloud3pm because they are
# missing on >30% of station-days and including them costs more than it adds.
COVARIATES: list[str] = [
    "MinTemp", "MaxTemp",
    "Humidity9am", "Humidity3pm",
    "Pressure9am", "Pressure3pm",
    "WindSpeed9am", "WindSpeed3pm",
    "Temp9am", "Temp3pm",
]
FFILL_LIMIT_DAYS: int = 7

# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------
FREQ: str = "D"
HORIZON: int = 5          # predicting day t+5
INPUT_SIZE: int = 60      # 60-day lookback (~2 monthly cycles)

# Chronological split. Captures full annual seasonality in val and test.
TRAIN_END: str = "2015-06-30"
VAL_END: str = "2016-06-30"
TEST_END: str = "2017-06-25"

# ---------------------------------------------------------------------------
# Model training (CPU profile)
# ---------------------------------------------------------------------------
ACCELERATOR: str = "cpu"
MAX_STEPS: int = 1500
BATCH_SIZE: int = 256
LEARNING_RATE: float = 1e-3
VAL_SIZE_DAYS: int = 365  # neuralforecast internal val window (within fit)

# Cache for the expensive rolling-forecast step. Delete this parquet file
# (or bump `CACHE_VERSION`) to force a retrain.
CV_CACHE_PATH: Path = REPORTS_DIR / "cv_df_cache.parquet"
CACHE_VERSION: str = "v1"

# ---------------------------------------------------------------------------
# Ensemble layer (Croston + BottomUp + XGBoost meta-learner)
# ---------------------------------------------------------------------------
CROSTON_CACHE_PATH: Path = REPORTS_DIR / "croston_cv_cache.parquet"
META_FEATURES_CACHE_PATH: Path = REPORTS_DIR / "meta_features_cache.parquet"
ENSEMBLE_MODEL_PATH: Path = REPORTS_DIR / "xgb_meta.json"

XGB_PARAMS: dict = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    eval_metric="logloss",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
)

# Class-imbalance handling for the XGBoost meta-learner.
# None = compute (negative / positive) on the training fold at fit time.
# Set to a fixed float to override.
#
# Empirically (see notes in CLAUDE.md), enabling scale_pos_weight=auto
# *worsens* F2 and miss rate on this dataset: it inflates the probability
# scale, the F2-optimal threshold shifts up to compensate, and the operating
# point lands in a more precision-friendly region. Leaving as 1.0 (off).
XGB_SCALE_POS_WEIGHT: float | None = 1.0

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
BOOTSTRAP_ITERS: int = 1000
ECE_BINS: int = 10
F_BETA: float = 2.0  # F2: weights recall (umbrella misses) more than precision
