# 5-Day-Ahead Rain Forecasting (weatherAUS)

Will it rain in 5 days? End-to-end forecasting pipeline for the [weatherAUS](data/weatherAUS2.csv) dataset (50 Australian Bureau of Meteorology stations, 2008-12-01 → 2017-06-25). The deliverable is a calibrated probability of rain at day t+5 per station, primarily for a B2C "do I need an umbrella?" use case.

## What's inside

```
main.ipynb                  Single end-to-end notebook (the deliverable)
src/                        Helper modules called from the notebook
data/                       weatherAUS2.csv + dataset description PDF
reports/                    Figures, model_summary.csv, forecasts/test_forecasts_h5.csv
pyproject.toml              Project metadata + dependency declarations
uv.lock                     Fully resolved, reproducible dependency lock
requirements.txt            Legacy pip-style export (kept for non-uv environments)
CLAUDE.md                   Project conventions (env setup, schema, splits, metrics)
```

## Setup

This project uses a local `.venv` managed by [uv](https://github.com/astral-sh/uv). Dependencies are declared in [pyproject.toml](pyproject.toml) and pinned in [uv.lock](uv.lock).

```bash
uv sync
```

This creates `.venv` (Python 3.11–3.12) and installs every package from the lock file. To refresh after a `pyproject.toml` change, run `uv lock && uv sync`.

Verify the stack:
```bash
uv run python -c "import neuralforecast, torch; print(neuralforecast.__version__, torch.__version__)"
```

Then open [main.ipynb](main.ipynb) and run all cells (select the `.venv` kernel).

## Models compared

| Tier | Model | Description |
|---|---|---|
| Baseline | persistence | `rain[t+5] = rain[t]` — trivial floor |
| Baseline | climatology | `P(rain)` by `(location, day_of_year)` — captures seasonality |
| Base | **N-BEATSx** | Nixtla `neuralforecast.models.NBEATSx` with covariates as historical exogenous |
| Base | **N-HiTS** | Nixtla `neuralforecast.models.NHITS` with same exogenous setup |
| Base | **Croston family** | ADIDA, IMAPA, CrostonClassic, CrostonOptimized, CrostonSBA, TSB via `statsforecast` — intermittent-demand decomposition `P(non-zero) × E[size]` |
| Meta | **XGBoost ensemble** | Stacks all base forecasts + BottomUp hierarchical aggregates (state, national means) + current-day weather covariates + calendar features |

A single global model is trained across all 49 stations, with `Location` as a static categorical exogenous feature for the neural side. The notebook uses `cross_validation(refit=False)` to fit once on `train` and roll forward 1 day at a time across `val + test`, producing horizon-5 predictions for each (station, day). The XGBoost meta-learner trains on val only (temporal block split for early stopping).

## Key conventions

- **Semicolon-delimited CSV.** `NA` is the missing sentinel.
- **Rain threshold = 1.0 mm** (Australian BoM standard).
- **Horizon is fixed at 5 days.** Headline metrics filter the day-5 row only.
- **No random splits.** Chronological by absolute date: train ≤ 2015-06-30, val 2015-07-01 → 2016-06-30, test 2016-07-01 → 2017-06-25.
- **B2C metric priority**: F2 (recall-weighted) and miss rate, then PR-AUC, then Brier.


## Notes on results

5-day-ahead local rain forecasting from station-only covariates is genuinely hard. The discriminative power of all models in this comparison degrades from AUC ~0.77 at h=1 to ~0.58 at h=5 — close to climatology, because seasonality is the dominant signal at this horizon. The XGBoost ensemble closes a meaningful gap on the B2C metrics (F2 and miss rate) by combining base forecasts with current-day humidity/pressure and BottomUp regional context, but the fundamental discriminative ceiling at h=5 is dictated by the absence of atmospheric (NWP) input. A production system at h=5 would need NWP features or satellite data to close the rest of the gap.

## Windows / portability

All paths use `pathlib.Path` so forward and back slashes both work. Wheels for `torch` and `neuralforecast` are pure-Python or have prebuilt CPU wheels on PyPI, so no C++ toolchain is required.
