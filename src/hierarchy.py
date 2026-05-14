"""Station-to-state mapping and BottomUp aggregation for hierarchical forecasts.

The hierarchy is 3-level: Total Australia -> State (8 incl. ACT + 1 external) -> Station.

We use **mean** aggregation rather than sum for the upper levels so units stay
interpretable as millimetres of rainfall at every level. Strictly speaking
this is "mean-BottomUp" rather than classical sum-BottomUp; mathematically
identical up to a constant factor per level.

With BottomUp reconciliation, the upper-level forecasts are entirely derived
from station forecasts, so we don't need to train Croston/etc at state and
total levels -- we just aggregate. This is the simplest and most stable form
of hierarchical reconciliation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Station-to-state mapping (49 BoM weather stations)
# Sources: Bureau of Meteorology station list + commonly used state assignments
# ---------------------------------------------------------------------------
STATION_TO_STATE: dict[str, str] = {
    # NSW (14)
    "Albury": "NSW", "BadgerysCreek": "NSW", "Cobar": "NSW",
    "CoffsHarbour": "NSW", "Moree": "NSW", "Newcastle": "NSW",
    "NorahHead": "NSW", "Penrith": "NSW", "Richmond": "NSW",
    "Sydney": "NSW", "SydneyAirport": "NSW", "WaggaWagga": "NSW",
    "Williamtown": "NSW", "Wollongong": "NSW",
    # ACT (3)
    "Canberra": "ACT", "MountGinini": "ACT", "Tuggeranong": "ACT",
    # VIC (10)
    "Ballarat": "VIC", "Bendigo": "VIC", "Dartmoor": "VIC",
    "Melbourne": "VIC", "MelbourneAirport": "VIC", "Mildura": "VIC",
    "Nhil": "VIC", "Portland": "VIC", "Sale": "VIC", "Watsonia": "VIC",
    # QLD (4)
    "Brisbane": "QLD", "Cairns": "QLD", "GoldCoast": "QLD", "Townsville": "QLD",
    # WA (7)
    "Albany": "WA", "PearceRAAF": "WA", "Perth": "WA", "PerthAirport": "WA",
    "SalmonGums": "WA", "Walpole": "WA", "Witchcliffe": "WA",
    # SA (4)
    "Adelaide": "SA", "MountGambier": "SA", "Nuriootpa": "SA", "Woomera": "SA",
    # TAS (2)
    "Hobart": "TAS", "Launceston": "TAS",
    # NT (4)
    "AliceSprings": "NT", "Darwin": "NT", "Katherine": "NT", "Uluru": "NT",
    # External territory in the Pacific - its own group for meteorological reasons
    "NorfolkIsland": "EXT",
}

STATES: list[str] = sorted(set(STATION_TO_STATE.values()))
TOTAL_ID: str = "AUS"


def add_state_column(df: pd.DataFrame, station_col: str = "unique_id", out_col: str = "state") -> pd.DataFrame:
    """Append a state column to a long-format DataFrame keyed by station name."""
    df = df.copy()
    df[out_col] = df[station_col].map(STATION_TO_STATE)
    missing = df[df[out_col].isna()][station_col].unique().tolist()
    if missing:
        raise KeyError(f"stations missing from STATION_TO_STATE: {missing}")
    return df


def bottom_up_aggregate(
    station_forecasts: pd.DataFrame,
    model_cols: list[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """BottomUp-aggregate station-level forecasts to state and total.

    Aggregation is by mean (preserves mm units across levels).

    Returns:
        state_df: rows keyed by (state, cutoff, ds) with one column per model
        total_df: rows keyed by (cutoff, ds) with one column per model
    """
    df = add_state_column(station_forecasts, station_col=id_col, out_col="state")
    state_df = (
        df.groupby(["state", cutoff_col, time_col], as_index=False)[model_cols]
        .mean()
    )
    total_df = (
        df.groupby([cutoff_col, time_col], as_index=False)[model_cols]
        .mean()
        .assign(level=TOTAL_ID)
    )
    return state_df, total_df


def check_mapping_total(stations: list[str]) -> None:
    """Assert every station is mapped to a state; raise otherwise.

    Called at import time of `src.ensemble` to catch missing mappings early
    if the station list ever changes.
    """
    missing = [s for s in stations if s not in STATION_TO_STATE]
    if missing:
        raise AssertionError(
            f"{len(missing)} station(s) missing from STATION_TO_STATE: {missing}"
        )
