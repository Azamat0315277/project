"""Rain-classification metrics for the B2C umbrella decision.

Metric priority (decreasing): F2, miss_rate, PR-AUC, Brier, ECE.

- F2 (beta=2) weights recall 4x more than precision: a missed rainy day
  (user gets wet) is much worse than a false alarm (umbrella in the sun).
- miss_rate = 1 - recall on the rain class is the headline operational metric.
- Bootstrap CIs are paired-sample at the prediction level.
"""
from __future__ import annotations
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_score,
    recall_score,
)

from src import config


# ---------------------------------------------------------------------------
# Single-shot metrics
# ---------------------------------------------------------------------------
def miss_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - recall on the positive (rain) class. NaN if no positives present."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0:
        return float("nan")
    return 1.0 - recall_score(y_true, y_pred, zero_division=0)


def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FP / (FP + TN). NaN if no negatives present."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    neg = (y_true == 0)
    if neg.sum() == 0:
        return float("nan")
    return float((y_pred[neg] == 1).sum() / neg.sum())


def f2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(fbeta_score(y_true, y_pred, beta=config.F_BETA, zero_division=0))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = config.ECE_BINS
) -> float:
    """Equal-width ECE. Returns 0..1; lower is better."""
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if not in_bin.any():
            continue
        acc = y_true[in_bin].mean()
        conf = y_prob[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(acc - conf)
    return float(ece)


def compute_rain_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Aggregator. y_true is 0/1; y_prob is calibrated probability of rain."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "f2": f2(y_true, y_pred),
        "miss_rate": miss_rate(y_true, y_pred),
        "false_alarm_rate": false_alarm_rate(y_true, y_pred),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if y_true.sum() else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "positive_rate_true": float(y_true.mean()),
        "positive_rate_pred": float(y_pred.mean()),
        "n": int(len(y_true)),
        "threshold": float(threshold),
    }


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------
def bootstrap_metric(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    metric_fn: Callable,
    n_iter: int = config.BOOTSTRAP_ITERS,
    alpha: float = 0.05,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, float, float]:
    """Returns (point, lo, hi) at (1 - alpha) confidence.

    `metric_fn` may take either (y_true, y_pred) for thresholded metrics
    (f2, miss_rate, false_alarm_rate) or (y_true, y_prob) for probability
    metrics (pr_auc, brier, ece). Detection is by function identity.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    y_pred = (y_prob >= threshold).astype(int)

    prob_based = metric_fn not in (f2, miss_rate, false_alarm_rate)
    point = metric_fn(y_true, y_prob) if prob_based else metric_fn(y_true, y_pred)
    stats = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        idx = rng.integers(0, n, n)
        try:
            stats[i] = metric_fn(y_true[idx], y_prob[idx]) if prob_based else metric_fn(y_true[idx], y_pred[idx])
        except Exception:
            stats[i] = np.nan
    stats = stats[~np.isnan(stats)]
    if len(stats) == 0:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return float(point), lo, hi


def metrics_with_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
    n_iter: int = config.BOOTSTRAP_ITERS, seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Bootstrap CIs around f2, miss_rate, false_alarm_rate, pr_auc, brier."""
    rows = []
    for fn, name in [
        (f2, "f2"),
        (miss_rate, "miss_rate"),
        (false_alarm_rate, "false_alarm_rate"),
        (average_precision_score, "pr_auc"),
        (brier_score_loss, "brier"),
    ]:
        point, lo, hi = bootstrap_metric(y_true, y_prob, threshold, fn, n_iter=n_iter, seed=seed)
        rows.append({"metric": name, "point": point, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------
def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Pick a decision threshold on val.

    Strategy:
    1. Sweep F2 over a fine grid (linspace + score quantiles).
    2. If the F2 maximum exceeds the trivial "always positive" F2 by a margin,
       use the F2-argmax threshold (the model genuinely benefits from a cutoff).
    3. Otherwise, fall back to threshold = base_rate (the positive-class prior).
       This is the Brier-optimal cut for a weak discriminator: predict positive
       only when the model's probability beats chance. Defensible operating
       point even when the model can't beat the F2 ceiling.

    F2 trivial = 5*p / (4*p + 1) where p = positive_rate. With positive_rate
    ~ 0.24, the ceiling is ~0.62 — any model not clearing this margin has no
    F2-favourable cutoff.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    base_rate = float(y_true_arr.mean()) if len(y_true_arr) else 0.5

    if grid is None:
        finite = np.asarray(y_prob)[~np.isnan(y_prob)]
        if len(finite):
            qs = np.quantile(finite, np.linspace(0.01, 0.99, 99))
            base = np.linspace(0.01, 0.99, 99)
            grid = np.unique(np.concatenate([base, qs, [base_rate]]))
        else:
            grid = np.linspace(0.01, 0.99, 99)

    rows = []
    for t in grid:
        y_pred = (y_prob >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "f2": f2(y_true_arr, y_pred),
            "miss_rate": miss_rate(y_true_arr, y_pred),
            "false_alarm_rate": false_alarm_rate(y_true_arr, y_pred),
        })
    sweep = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)

    f2_trivial = (5.0 * base_rate) / (4.0 * base_rate + 1.0) if base_rate > 0 else 0.0
    f2_argmax = sweep["f2"].idxmax()
    f2_max = float(sweep.loc[f2_argmax, "f2"])
    t_argmax = float(sweep.loc[f2_argmax, "threshold"])

    # If F2 max only ties the trivial ceiling (within 1%), the model has no
    # F2-favorable operating point. Fall back to threshold = base_rate.
    if f2_max <= f2_trivial * 1.01:
        best_t = base_rate
    else:
        best_t = t_argmax
    return best_t, sweep


# ---------------------------------------------------------------------------
# Per-station breakdown
# ---------------------------------------------------------------------------
def per_station_metrics(
    df: pd.DataFrame,
    threshold: float,
    prob_col: str,
    truth_col: str = "y_true",
    id_col: str = "unique_id",
) -> pd.DataFrame:
    """Compute headline metrics per `unique_id`, sorted by miss_rate desc."""
    out = []
    for uid, g in df.groupby(id_col):
        m = compute_rain_metrics(g[truth_col].values, g[prob_col].values, threshold)
        m["unique_id"] = uid
        out.append(m)
    res = pd.DataFrame(out).set_index("unique_id")
    return res.sort_values("miss_rate", ascending=False, na_position="last")
