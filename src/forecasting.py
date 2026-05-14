"""Forecasting: baselines + N-BEATS / N-HiTS via Nixtla neuralforecast.

Design choices:

- For "N-BEATS" we use `NBEATSx` (Olivares et al. 2022), the exogenous-enabled
  variant. Vanilla `NBEATS` in neuralforecast is strictly univariate and
  rejects `hist_exog_list`/`stat_exog_list`. Since the weather covariates
  (humidity, pressure, wind) carry strong signal for rain, NBEATSx is what
  the customer actually wants when they say "N-BEATS" for this task.
- Both deep models are trained with MAE loss to predict Rainfall mm directly.
  MAE is robust to the zero-inflated, heavy-tailed nature of daily rainfall
  better than MSE, and dodges the parametric assumptions of DistributionLoss
  (rainfall is decidedly not Poisson).
- The raw mm prediction at horizon=5 is converted to a rain probability by
  isotonic calibration on the validation set (see `src/calibration.py`):
  isotonic learns a monotonic mapping `predicted_mm -> P(rain>=1mm)` with
  no parametric form, exactly the right tool here.
- A single global model is trained across all 50 stations; `Location` is
  passed as a static categorical via `stat_exog_list`.

Public surface:
    select_day5(fcst_df)              -> filter to the h=5 row per station
    make_neural_models()              -> [NBEATSx, NHITS] list with CPU config
    make_croston_models()             -> [ADIDA, IMAPA, CrostonClassic, ...] from statsforecast
    run_croston_rolling(...)          -> StatsForecast.cross_validation wrapper
    PersistenceBaseline               -> rain[t+5] = rain[t]
    ClimatologyBaseline               -> P(rain | location, day_of_year)
    forecast_to_score(fcst_df, model) -> raw mm prediction as a probability score
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


# ---------------------------------------------------------------------------
# neuralforecast model factory
# ---------------------------------------------------------------------------
def make_neural_models():
    """Construct [NBEATSx, NHITS] with CPU-friendly hyperparameters.

    Imported lazily so the module loads even before pytorch/neuralforecast
    are installed (useful when `src.data` is needed for EDA only).
    """
    from neuralforecast.models import NBEATSx, NHITS
    from neuralforecast.losses.pytorch import MAE

    common = dict(
        h=config.HORIZON,
        input_size=config.INPUT_SIZE,
        loss=MAE(),
        max_steps=config.MAX_STEPS,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        stat_exog_list=["location_id"],
        hist_exog_list=list(config.COVARIATES),
        scaler_type="robust",
        accelerator=config.ACCELERATOR,
        random_seed=config.RANDOM_SEED,
        enable_progress_bar=False,
    )
    return [
        NBEATSx(**common),
        NHITS(**common, n_freq_downsample=[2, 1, 1]),
    ]


# ---------------------------------------------------------------------------
# Croston-family base models for intermittent demand (rainfall is intermittent)
# ---------------------------------------------------------------------------
CROSTON_MODEL_NAMES: list[str] = [
    "ADIDA", "IMAPA", "CrostonClassic", "CrostonOptimized", "CrostonSBA", "TSB",
]


def make_croston_models():
    """Return the 6 intermittent-demand models requested by the customer.

    Designed for series with many zeros: Croston-family decomposes the forecast
    into demand size x demand rate, which fits rainfall (mostly dry days)
    structurally better than MAE point regression.

    TSB takes two smoothing constants; we use (0.2, 0.2) -- a standard moderate
    smoothing default. The others are parameter-free or auto-tuned internally.
    """
    from statsforecast.models import (
        ADIDA, IMAPA, CrostonClassic, CrostonOptimized, CrostonSBA, TSB,
    )
    return [
        ADIDA(), IMAPA(),
        CrostonClassic(), CrostonOptimized(), CrostonSBA(),
        TSB(alpha_d=0.2, alpha_p=0.2),
    ]


def run_croston_rolling(
    Y_df: pd.DataFrame,
    n_windows: int,
    step_size: int = 1,
) -> pd.DataFrame:
    """Roll Croston-family models forward step_size days at a time.

    Args:
        Y_df: long format with [unique_id, ds, y]. Pass STATION-level data
              (1 series per station); higher hierarchy levels are derived
              by BottomUp aggregation in src.hierarchy, no need to train at
              upper levels separately.
        n_windows: number of rolling origins (= val_days + test_days).
        step_size: days to advance the cutoff between origins.

    Returns the StatsForecast cross_validation output with columns:
        [unique_id, ds, cutoff, y, ADIDA, IMAPA, CrostonClassic,
         CrostonOptimized, CrostonSBA, TSB]
    """
    from statsforecast import StatsForecast

    # n_jobs=1 on Windows: multiprocessing spawn needs an `if __name__ == "__main__"`
    # guard which we cannot enforce inside Jupyter. The 6 Croston models on
    # 49 stations are fast enough single-threaded.
    sf = StatsForecast(
        models=make_croston_models(),
        freq=config.FREQ,
        n_jobs=1,
    )
    cv = sf.cross_validation(
        df=Y_df[["unique_id", "ds", "y"]],
        h=config.HORIZON,
        step_size=step_size,
        n_windows=n_windows,
    )
    # statsforecast returns a polars or pandas frame depending on version; force pandas
    if hasattr(cv, "to_pandas"):
        cv = cv.to_pandas()
    return cv.reset_index(drop=True) if "cutoff" in cv.columns else cv.reset_index()


def select_day5(fcst_df: pd.DataFrame, id_col: str = "unique_id") -> pd.DataFrame:
    """Filter NeuralForecast output to the h=5 row per series.

    `neuralforecast.predict()` returns h rows per `unique_id` ordered by `ds`.
    The last row is horizon h (day 5 in our setup). Return one row per station.
    """
    return fcst_df.sort_values([id_col, "ds"]).groupby(id_col, as_index=False).tail(1)


def forecast_to_score(fcst_df: pd.DataFrame, model_col: str) -> np.ndarray:
    """Raw mm prediction as a monotonic score for IsotonicCalibrator.

    We do NOT clip negative predictions. Isotonic regression is monotonic
    and uses the full ordering of the raw outputs; negative predictions
    carry signal ("the model thinks this is unusually dry"), and clipping
    them would collapse that information onto the base rate.
    """
    return fcst_df[model_col].astype(float).values


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
@dataclass
class BaselinePrediction:
    """Aligned arrays: y_true (0/1 is-rain on day t+5), y_score (probability/score)."""
    unique_id: np.ndarray
    ds: np.ndarray
    y_true: np.ndarray
    y_score: np.ndarray


class PersistenceBaseline:
    """Predict rain in 5 days == rain today.

    Score is binary (0.0 or 1.0). Trivially calibrated to the train rain rate
    if you average — but treated as a hard score here for the threshold sweep.
    """

    name = "persistence"

    def fit(self, train: pd.DataFrame) -> "PersistenceBaseline":
        # Stateless.
        return self

    def predict(self, df: pd.DataFrame) -> BaselinePrediction:
        """`df` is long format with columns [unique_id, ds, y].

        We construct (X=today's rain indicator, y=day-t+5's rain indicator)
        per station, dropping rows where either side is missing.
        """
        h = config.HORIZON
        thr = config.RAIN_THRESHOLD_MM
        out_ids, out_ds, out_y, out_score = [], [], [], []
        for uid, g in df.sort_values(["unique_id", "ds"]).groupby("unique_id"):
            y = g["y"].values
            ds = g["ds"].values
            if len(y) <= h:
                continue
            today = (y[:-h] >= thr).astype(float)
            future = (y[h:] >= thr).astype(float)
            n = len(today)
            out_ids.append(np.full(n, uid))
            out_ds.append(ds[h:])
            out_score.append(today)
            out_y.append(future)
        return BaselinePrediction(
            unique_id=np.concatenate(out_ids) if out_ids else np.array([]),
            ds=np.concatenate(out_ds) if out_ds else np.array([]),
            y_true=np.concatenate(out_y) if out_y else np.array([]),
            y_score=np.concatenate(out_score) if out_score else np.array([]),
        )


class ClimatologyBaseline:
    """Predict P(rain) = historical mean rain rate by (location, day_of_year).

    This captures seasonality with zero modeling effort and is a strong floor
    on long-horizon weather forecasting tasks.
    """

    name = "climatology"

    def __init__(self) -> None:
        self.rate_by_loc_doy: dict[tuple[str, int], float] = {}
        self.global_rate: float = 0.0

    def fit(self, train: pd.DataFrame) -> "ClimatologyBaseline":
        thr = config.RAIN_THRESHOLD_MM
        d = train.assign(is_rain=(train["y"] >= thr).astype(float),
                         doy=pd.to_datetime(train["ds"]).dt.dayofyear)
        rates = d.groupby(["unique_id", "doy"])["is_rain"].mean()
        self.rate_by_loc_doy = rates.to_dict()
        self.global_rate = float(d["is_rain"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> BaselinePrediction:
        h = config.HORIZON
        thr = config.RAIN_THRESHOLD_MM
        out_ids, out_ds, out_y, out_score = [], [], [], []
        for uid, g in df.sort_values(["unique_id", "ds"]).groupby("unique_id"):
            y = g["y"].values
            ds = pd.to_datetime(g["ds"]).values
            if len(y) <= h:
                continue
            future = (y[h:] >= thr).astype(float)
            future_ds = pd.to_datetime(ds[h:])
            doys = pd.DatetimeIndex(future_ds).dayofyear.values
            scores = np.array([
                self.rate_by_loc_doy.get((uid, int(d)), self.global_rate)
                for d in doys
            ])
            n = len(future)
            out_ids.append(np.full(n, uid))
            out_ds.append(future_ds.values)
            out_score.append(scores)
            out_y.append(future)
        return BaselinePrediction(
            unique_id=np.concatenate(out_ids) if out_ids else np.array([]),
            ds=np.concatenate(out_ds) if out_ds else np.array([]),
            y_true=np.concatenate(out_y) if out_y else np.array([]),
            y_score=np.concatenate(out_score) if out_score else np.array([]),
        )
