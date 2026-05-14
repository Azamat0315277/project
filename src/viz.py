"""Plotting helpers. Every plot persists a PNG to REPORTS_DIR.

Functions return a matplotlib Figure (for inline display) and side-effect
a PNG file (for the report).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config


def set_style() -> None:
    """Apply consistent matplotlib/seaborn defaults. Call once at notebook top."""
    sns.set_theme(context="notebook", style="whitegrid", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "figure.figsize": (8.0, 4.5),
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def savefig(name: str, fig: plt.Figure | None = None) -> Path:
    """Save figure to reports/<name>.png. Returns the path."""
    if not name:
        return Path()
    fig = fig or plt.gcf()
    fig.tight_layout()
    out = config.REPORTS_DIR / f"{name}.png"
    fig.savefig(out, bbox_inches="tight")
    return out


# ---------------------------------------------------------------------------
# EDA plots
# ---------------------------------------------------------------------------
def plot_rain_rate_by_location(df: pd.DataFrame, name: str = "rain_rate_by_location") -> plt.Figure:
    """Per-station historical rain rate (Rainfall >= threshold)."""
    is_rain = (df[config.TARGET_COL] >= config.RAIN_THRESHOLD_MM).astype(int)
    rate = is_rain.groupby(df[config.LOCATION_COL]).mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(6, 0.18 * len(rate))))
    ax.barh(rate.index, rate.values, color="#4C78A8")
    ax.set_xlabel("P(rain) = P(Rainfall >= 1mm)")
    ax.set_title("Historical rain rate by station")
    ax.axvline(rate.mean(), color="k", linestyle="--", alpha=0.6, label=f"mean={rate.mean():.2f}")
    ax.legend(loc="lower right")
    savefig(name, fig)
    return fig


def plot_missingness(df: pd.DataFrame, name: str = "missingness") -> plt.Figure:
    """Bar chart of NaN fraction per column."""
    miss = df.isna().mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(miss))))
    ax.barh(miss.index, miss.values, color="#E45756")
    ax.set_xlabel("fraction missing")
    ax.set_title("Missingness by column")
    ax.axvline(0.3, color="k", linestyle="--", alpha=0.4, label="30%")
    ax.legend(loc="lower right")
    savefig(name, fig)
    return fig


def plot_rain_rate_by_month(df: pd.DataFrame, name: str = "rain_rate_by_month") -> plt.Figure:
    """Mean rain rate by calendar month, with per-station spread."""
    d = df.copy()
    d["month"] = pd.to_datetime(d[config.DATE_COL]).dt.month
    d["is_rain"] = (d[config.TARGET_COL] >= config.RAIN_THRESHOLD_MM).astype(float)
    monthly = d.groupby([config.LOCATION_COL, "month"])["is_rain"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=monthly, x="month", y="is_rain", ax=ax, color="#4C78A8")
    ax.set_ylabel("P(rain) across stations")
    ax.set_title("Seasonal rain rate (boxplot over 50 stations)")
    savefig(name, fig)
    return fig


# ---------------------------------------------------------------------------
# Forecasting / evaluation plots
# ---------------------------------------------------------------------------
def plot_reliability_diagram(
    y_true: np.ndarray, y_prob: np.ndarray,
    n_bins: int = config.ECE_BINS,
    name: str = "reliability", title: str = "Reliability diagram",
) -> plt.Figure:
    """Predicted prob vs empirical frequency, per bin. Marker size = bin count."""
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers, fracs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if not in_bin.any():
            continue
        centers.append(y_prob[in_bin].mean())
        fracs.append(y_true[in_bin].mean())
        counts.append(int(in_bin.sum()))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    if counts:
        sizes = 20 + 200 * np.array(counts) / max(counts)
        ax.scatter(centers, fracs, s=sizes, color="#4C78A8", edgecolor="k", label="model")
    ax.set_xlabel("predicted P(rain)")
    ax.set_ylabel("observed rain frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(loc="upper left")
    savefig(name, fig)
    return fig


def plot_threshold_sweep(sweep_df: pd.DataFrame, chosen: float, name: str = "threshold_sweep") -> plt.Figure:
    """F2 / miss_rate / false_alarm_rate vs threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df["threshold"], sweep_df["f2"], marker="o", label="F2", color="#4C78A8")
    ax.plot(sweep_df["threshold"], sweep_df["miss_rate"], marker="s", label="miss rate", color="#E45756")
    ax.plot(sweep_df["threshold"], sweep_df["false_alarm_rate"], marker="^", label="false alarm rate", color="#54A24B")
    ax.axvline(chosen, color="k", linestyle="--", alpha=0.6, label=f"chosen={chosen:.2f}")
    ax.set_xlabel("decision threshold P(rain)")
    ax.set_ylabel("value")
    ax.set_title("Threshold sweep on validation")
    ax.legend(loc="best")
    savefig(name, fig)
    return fig


def plot_per_station_metrics(
    per_station: pd.DataFrame, metric: str = "miss_rate",
    name: str = "per_station_miss_rate", flag_threshold: float = 0.5,
) -> plt.Figure:
    """Horizontal bar chart of a per-station metric, with a flag line."""
    s = per_station[metric].dropna().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(6, 0.18 * len(s))))
    colors = ["#E45756" if v > flag_threshold else "#4C78A8" for v in s.values]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(flag_threshold, color="k", linestyle="--", alpha=0.6, label=f"flag>{flag_threshold}")
    ax.set_xlabel(metric)
    ax.set_title(f"Per-station {metric}")
    ax.legend(loc="lower right")
    savefig(name, fig)
    return fig


def plot_model_comparison(
    summary: pd.DataFrame, metric: str = "f2", name: str = "model_comparison",
) -> plt.Figure:
    """Bar chart comparing models on a single metric, with CI error bars if available."""
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(summary))
    ax.bar(x, summary[metric].values, color="#4C78A8")
    if f"{metric}_lo" in summary.columns and f"{metric}_hi" in summary.columns:
        err_lo = summary[metric].values - summary[f"{metric}_lo"].values
        err_hi = summary[f"{metric}_hi"].values - summary[metric].values
        ax.errorbar(x, summary[metric].values, yerr=[err_lo, err_hi], fmt="none", ecolor="k", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"].values, rotation=20, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Model comparison: {metric} on test")
    savefig(name, fig)
    return fig
