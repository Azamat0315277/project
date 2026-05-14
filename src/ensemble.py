"""XGBoost meta-learner over base forecasts + current-day covariates + lag features.

The meta-learner sees, per (station, forecast_origin, h=5 target):
  - Cached neural forecasts (NBEATSx, NHITS) at the station level         [2]
  - Croston-family forecasts at the station level                         [6]
  - BottomUp-aggregated state-level Croston means                         [6]
  - BottomUp-aggregated national Croston means                            [6]
  - Current-day weather covariates AT the forecast origin                 [10]
  - Lag rainfall sums (7-day, 30-day) + rain-day count (7-day)            [3]
  - Rolling 5-day means of humidity/pressure                              [4]
  - Calendar features for the target day                                  [2]
  - Label-encoded station_id and state_id                                 [2]
  -----------------------------------------------------------------------------
  Total: 41 features

It is trained on the VAL period only -- the cv_df cache contains predictions
for both val and test, but using train-period predictions would leak the
neural models' own training signal into the meta. Temporal block split inside
val for early stopping. Class imbalance handled via XGBoost's `scale_pos_weight`,
computed automatically from the training fold's positive rate.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src import config, hierarchy
from src.forecasting import CROSTON_MODEL_NAMES


NEURAL_MODEL_NAMES: list[str] = ["NBEATSx", "NHITS"]
COVARIATE_COLS: list[str] = list(config.COVARIATES)

# Lag / rolling features derived from per-station rainfall + covariate history.
# Computed once over the full reindexed frame; merged onto each row at its
# `cutoff` date, so each window uses only past-and-current values (no leakage).
LAG_FEATURE_COLS: list[str] = [
    "rain_sum_7d", "rain_sum_30d", "rain_days_7d",
    "humidity9am_5d_mean", "humidity3pm_5d_mean",
    "pressure9am_5d_mean", "pressure3pm_5d_mean",
]


def compute_lag_features(reindexed_df: pd.DataFrame) -> pd.DataFrame:
    """Per-station rolling-window features.

    All windows are right-aligned (include the current day) so the value at
    `cutoff` is computable from data through `cutoff`. No look-ahead.

    Returns a frame keyed by (`Location`, `Date`) with the LAG_FEATURE_COLS.
    """
    loc_col = config.LOCATION_COL
    date_col = config.DATE_COL

    df = reindexed_df.sort_values([loc_col, date_col]).copy()
    grp = df.groupby(loc_col, sort=False, group_keys=False)

    out = df[[loc_col, date_col]].copy()
    out["rain_sum_7d"] = grp["Rainfall"].transform(
        lambda s: s.rolling(7, min_periods=1).sum()
    )
    out["rain_sum_30d"] = grp["Rainfall"].transform(
        lambda s: s.rolling(30, min_periods=1).sum()
    )
    out["rain_days_7d"] = grp["Rainfall"].transform(
        lambda s: (s >= config.RAIN_THRESHOLD_MM).astype(float)
                  .rolling(7, min_periods=1).sum()
    )
    for src_col, out_col in [
        ("Humidity9am", "humidity9am_5d_mean"),
        ("Humidity3pm", "humidity3pm_5d_mean"),
        ("Pressure9am", "pressure9am_5d_mean"),
        ("Pressure3pm", "pressure3pm_5d_mean"),
    ]:
        out[out_col] = grp[src_col].transform(
            lambda s: s.rolling(5, min_periods=1).mean()
        )
    return out


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------
def build_meta_features(
    neural_cv: pd.DataFrame,
    croston_cv: pd.DataFrame,
    raw_df: pd.DataFrame,
    horizon: int = config.HORIZON,
) -> pd.DataFrame:
    """Build the full feature matrix for XGBoost.

    Args:
        neural_cv: long-format DataFrame from `reports/cv_df_cache.parquet`.
                   Columns: unique_id, ds, cutoff, NBEATSx, NHITS, y.
        croston_cv: long-format DataFrame from `reports/croston_cv_cache.parquet`.
                    Columns: unique_id, ds, cutoff, y, ADIDA, IMAPA, CrostonClassic,
                    CrostonOptimized, CrostonSBA, TSB.
        raw_df: original raw frame with [Date, Location, MinTemp, MaxTemp, ...].
                After `data.reindex_daily` is preferred (no missing covariates).
        horizon: filter to this horizon (== 5 in our setup).

    Returns:
        DataFrame indexed by (unique_id, cutoff, ds) with columns:
          y, y_true, NBEATSx, NHITS,
          {model}_station for model in CROSTON_MODEL_NAMES,
          {model}_state   for model in CROSTON_MODEL_NAMES,
          {model}_total   for model in CROSTON_MODEL_NAMES,
          MinTemp, MaxTemp, Humidity9am, ..., Temp3pm,
          target_doy_sin, target_doy_cos,
          state_id, station_id
    """
    neural = neural_cv.copy()
    croston = croston_cv.copy()
    neural["cutoff"] = pd.to_datetime(neural["cutoff"])
    neural["ds"] = pd.to_datetime(neural["ds"])
    croston["cutoff"] = pd.to_datetime(croston["cutoff"])
    croston["ds"] = pd.to_datetime(croston["ds"])

    neural["h"] = (neural["ds"] - neural["cutoff"]).dt.days
    croston["h"] = (croston["ds"] - croston["cutoff"]).dt.days
    neural = neural[neural["h"] == horizon].copy()
    croston = croston[croston["h"] == horizon].copy()

    # ---- BottomUp aggregates from the station-level Croston forecasts ------
    state_df, total_df = hierarchy.bottom_up_aggregate(
        croston, model_cols=CROSTON_MODEL_NAMES,
    )
    croston = hierarchy.add_state_column(croston)

    # Rename station-level Croston columns to *_station, state/total mirrors get *_state and *_total
    station_renames = {m: f"{m}_station" for m in CROSTON_MODEL_NAMES}
    state_renames = {m: f"{m}_state" for m in CROSTON_MODEL_NAMES}
    total_renames = {m: f"{m}_total" for m in CROSTON_MODEL_NAMES}

    croston_station = croston.rename(columns=station_renames)[
        ["unique_id", "cutoff", "ds", "state", "y"] + list(station_renames.values())
    ]
    state_df = state_df.rename(columns=state_renames)
    total_df = total_df.rename(columns=total_renames).drop(columns=["level"], errors="ignore")

    # ---- Merge neural + croston station + state + total --------------------
    feats = croston_station.merge(
        neural[["unique_id", "cutoff", "ds"] + NEURAL_MODEL_NAMES],
        on=["unique_id", "cutoff", "ds"], how="inner",
    )
    feats = feats.merge(state_df, on=["state", "cutoff", "ds"], how="left")
    feats = feats.merge(total_df, on=["cutoff", "ds"], how="left")

    # ---- Current-day covariates at the forecast origin (cutoff) -----------
    cov = raw_df[[config.LOCATION_COL, config.DATE_COL] + COVARIATE_COLS].copy()
    cov = cov.rename(columns={config.LOCATION_COL: "unique_id", config.DATE_COL: "cutoff"})
    cov["cutoff"] = pd.to_datetime(cov["cutoff"])
    feats = feats.merge(cov, on=["unique_id", "cutoff"], how="left")

    # ---- Lag / rolling features (right-aligned through cutoff) ------------
    lag = compute_lag_features(raw_df)
    lag = lag.rename(
        columns={config.LOCATION_COL: "unique_id", config.DATE_COL: "cutoff"}
    )
    lag["cutoff"] = pd.to_datetime(lag["cutoff"])
    feats = feats.merge(lag, on=["unique_id", "cutoff"], how="left")

    # ---- Calendar features for the TARGET day (ds) ------------------------
    doy = feats["ds"].dt.dayofyear
    feats["target_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["target_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # ---- Static label encodings ------------------------------------------
    stations = sorted(feats["unique_id"].unique().tolist())
    station_codes = {s: i for i, s in enumerate(stations)}
    state_codes = {s: i for i, s in enumerate(hierarchy.STATES)}
    feats["station_id"] = feats["unique_id"].map(station_codes).astype(np.int32)
    feats["state_id"] = feats["state"].map(state_codes).astype(np.int32)

    # ---- Target ----------------------------------------------------------
    feats["y_true"] = (feats["y"] >= config.RAIN_THRESHOLD_MM).astype(int)

    return feats.reset_index(drop=True)


def feature_columns() -> list[str]:
    """The fixed feature column list the meta-learner consumes."""
    croston_levels = (
        [f"{m}_station" for m in CROSTON_MODEL_NAMES]
        + [f"{m}_state" for m in CROSTON_MODEL_NAMES]
        + [f"{m}_total" for m in CROSTON_MODEL_NAMES]
    )
    return (
        NEURAL_MODEL_NAMES
        + croston_levels
        + COVARIATE_COLS
        + LAG_FEATURE_COLS
        + ["target_doy_sin", "target_doy_cos", "state_id", "station_id"]
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def temporal_split(
    feats: pd.DataFrame, frac_train: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a val-period feature frame chronologically by cutoff date.

    The earliest 80% of cutoffs go to xgb_train; the latest 20% to xgb_eval
    (used for early stopping). No randomness, no row leakage across the boundary.
    """
    cutoffs = np.sort(feats["cutoff"].unique())
    split_at = cutoffs[int(len(cutoffs) * frac_train)]
    train = feats[feats["cutoff"] < split_at].reset_index(drop=True)
    eval_ = feats[feats["cutoff"] >= split_at].reset_index(drop=True)
    return train, eval_


def train_meta_model(feats_val: pd.DataFrame):
    """Fit XGBClassifier on val features with temporal-block early stopping.

    Class imbalance is handled by `scale_pos_weight` -- either taken from
    `config.XGB_SCALE_POS_WEIGHT` if set, or computed from the train fold
    as `n_negative / n_positive` (the textbook default).

    Returns the fitted model. Caller is responsible for caching it.
    """
    import xgboost as xgb

    cols = feature_columns()
    xgb_train, xgb_eval = temporal_split(feats_val, frac_train=0.8)

    X_tr = xgb_train[cols].values
    y_tr = xgb_train["y_true"].values
    X_ev = xgb_eval[cols].values
    y_ev = xgb_eval["y_true"].values

    spw = config.XGB_SCALE_POS_WEIGHT
    if spw is None:
        n_pos = int(y_tr.sum())
        n_neg = int((y_tr == 0).sum())
        spw = (n_neg / n_pos) if n_pos > 0 else 1.0
    print(f"  XGB scale_pos_weight = {spw:.3f}  (n_pos={int(y_tr.sum())}, n_neg={int((y_tr == 0).sum())})")

    clf = xgb.XGBClassifier(scale_pos_weight=spw, **config.XGB_PARAMS)
    clf.fit(X_tr, y_tr, eval_set=[(X_ev, y_ev)], verbose=False)
    return clf


def predict_meta(model, feats: pd.DataFrame) -> np.ndarray:
    """Emit P(rain) on the given feature frame (val OR test)."""
    cols = feature_columns()
    return model.predict_proba(feats[cols].values)[:, 1]


def feature_importance_report(model, top_n: int = 25) -> pd.DataFrame:
    """Return XGBoost feature importance (gain) as a sorted DataFrame."""
    cols = feature_columns()
    booster = model.get_booster()
    raw = booster.get_score(importance_type="gain")
    # XGBoost names features f0..fN by default; map back to our names
    out = []
    for k, v in raw.items():
        idx = int(k.replace("f", ""))
        out.append({"feature": cols[idx], "gain": float(v)})
    df = pd.DataFrame(out).sort_values("gain", ascending=False).reset_index(drop=True)
    return df.head(top_n)
