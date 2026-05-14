"""Data loading and reshaping for the rain forecasting pipeline.

The pipeline consumes Nixtla `neuralforecast` long format:
    Y_df: columns = [unique_id, ds, y, <covariates...>]
    static_df: columns = [unique_id, location_id]

Functions are stateless and idempotent; `config` is the only side channel.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


# ---------------------------------------------------------------------------
# Raw load
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """Read the semicolon-delimited CSV with NA-as-string handling.

    Date is parsed into pandas datetime. No imputation here.
    """
    df = pd.read_csv(
        config.DATA_PATH,
        sep=";",
        na_values=["NA"],
        parse_dates=[config.DATE_COL],
    )
    return df


def validate(df: pd.DataFrame) -> dict:
    """Light schema check. Returns a report dict (no exceptions).

    Catches the day-1 mistakes: missing target/location, unexpected date range.
    """
    issues: list[str] = []
    for col in (config.DATE_COL, config.LOCATION_COL, config.TARGET_COL):
        if col not in df.columns:
            issues.append(f"missing required column: {col}")
    for col in config.COVARIATES:
        if col not in df.columns:
            issues.append(f"missing covariate column: {col}")
    return {
        "n_rows": len(df),
        "n_locations": df[config.LOCATION_COL].nunique() if config.LOCATION_COL in df else None,
        "date_min": df[config.DATE_COL].min() if config.DATE_COL in df else None,
        "date_max": df[config.DATE_COL].max() if config.DATE_COL in df else None,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Reindex + bounded imputation
# ---------------------------------------------------------------------------
def reindex_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Per-station, reindex to a regular daily date range and ffill covariates.

    `neuralforecast` requires a regular `ds` per `unique_id` AND every cell of
    every exogenous column to be non-NaN. We:
    - reindex each station from its min to its max observation date at freq='D'
    - forward-fill bounded covariates within a 7-day cap (per station)
    - station-median backfill for any still-NaN covariate cells
    - global-median backfill for covariates entirely missing at a station
      (e.g., a few sites never report pressure)
    - leave the target (Rainfall) NaN where missing; the long-format builder
      drops those rows.
    """
    cov_cols = [c for c in config.COVARIATES if c in df.columns]
    # Pre-compute global medians as a final safety net for stations that
    # never observed a covariate.
    global_med = {c: df[c].median() for c in cov_cols}

    frames = []
    for loc, g in df.groupby(config.LOCATION_COL, sort=False):
        g = g.sort_values(config.DATE_COL).set_index(config.DATE_COL)
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq=config.FREQ)
        g = g.reindex(full_idx)
        g[config.LOCATION_COL] = loc
        g[cov_cols] = g[cov_cols].ffill(limit=config.FFILL_LIMIT_DAYS)
        for c in cov_cols:
            med = g[c].median()
            if pd.notna(med):
                g[c] = g[c].fillna(med)
            else:
                # station has zero observations for this covariate; use global
                g[c] = g[c].fillna(global_med[c])
        frames.append(g.reset_index(names=config.DATE_COL))
    out = pd.concat(frames, ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# Long format for neuralforecast
# ---------------------------------------------------------------------------
def to_long_format(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert to Nixtla long format.

    Returns:
        Y_df: columns [unique_id, ds, y, *covariates] -- one row per station-day.
              Rows where y is NaN are dropped (NeuralForecast cannot fit on NaN
              targets; the regular daily index is still preserved for kept rows).
        static_df: columns [unique_id, location_id] -- integer-encoded location.
    """
    cov_cols = [c for c in config.COVARIATES if c in df.columns]
    Y = pd.DataFrame({
        "unique_id": df[config.LOCATION_COL].astype(str),
        "ds": pd.to_datetime(df[config.DATE_COL]),
        "y": df[config.TARGET_COL].astype(float),
    })
    for c in cov_cols:
        Y[c] = df[c].astype(float)
    Y = Y.dropna(subset=["y"]).reset_index(drop=True)

    locs = sorted(Y["unique_id"].unique().tolist())
    static_df = pd.DataFrame({
        "unique_id": locs,
        "location_id": np.arange(len(locs), dtype=np.int64),
    })
    return Y, static_df


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------
@dataclass
class Split:
    """Train/val/test long-format frames, each with the same columns as Y_df."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(Y_df: pd.DataFrame) -> Split:
    """Split by absolute dates from `config`. No randomness, no leakage."""
    train_end = pd.Timestamp(config.TRAIN_END)
    val_end = pd.Timestamp(config.VAL_END)
    test_end = pd.Timestamp(config.TEST_END)

    train = Y_df[Y_df["ds"] <= train_end].copy()
    val = Y_df[(Y_df["ds"] > train_end) & (Y_df["ds"] <= val_end)].copy()
    test = Y_df[(Y_df["ds"] > val_end) & (Y_df["ds"] <= test_end)].copy()
    return Split(train=train, val=val, test=test)
