# CLAUDE.md

Conventions and operational notes for this project — read me before making changes.

## What this project is

A 5-day-ahead rain forecasting pipeline for the [weatherAUS](data/weatherAUS2.csv) dataset (49 Australian stations, 2008-12-01 → 2017-06-25). The end deliverable is a calibrated probability of rain at day t+5 per station, primarily for a B2C "do I need an umbrella?" use case.

The pipeline is a **3-stage hierarchical ensemble**:

1. **Base models** — N-BEATSx and N-HiTS via `neuralforecast` (deep, covariate-aware) plus six Croston-family models via `statsforecast` (ADIDA, IMAPA, CrostonClassic, CrostonOptimized, CrostonSBA, TSB — intermittent-demand univariate forecasters that fit the zero-inflated rainfall structure).
2. **BottomUp aggregation** — station-level Croston forecasts are mean-aggregated to state (NSW, VIC, QLD, WA, SA, TAS, NT, ACT, EXT) and total levels. The XGBoost meta sees forecasts at all three levels.
3. **XGBoost meta-learner** — fits on the val period over base forecasts + current-day weather covariates + calendar features. This is the only stage where humidity/pressure/wind at the forecast origin enter as **direct** predictors of the day-5 target (not as inputs to a time-series window), which is where most of the new signal comes from.

Output lives in [reports/](reports/) (figures, summary CSV, model JSON) and [reports/forecasts/](reports/forecasts/) (test-period probabilities). Entry point: [main.ipynb](main.ipynb). Supporting modules in [src/](src/).

## Environment

This project uses a local `.venv` managed by [uv](https://github.com/astral-sh/uv). **Never `pip install` against global Python.**

Dependencies are declared in [pyproject.toml](pyproject.toml) and pinned in [uv.lock](uv.lock). Standard workflow:

```bash
uv sync                       # create/update .venv from uv.lock
uv add <package>              # add a new dep (updates pyproject + lock)
uv remove <package>           # drop a dep
uv lock                       # re-resolve after manual pyproject.toml edits
uv lock --upgrade-package X   # bump a single pinned dep
```

`requirements.txt` is retained as a legacy export for environments that can't use `uv sync` directly. Regenerate it from the lock with `uv export --no-hashes --format requirements-txt > requirements.txt`. Do not hand-edit it — the lock is the source of truth.

Verify the stack:
```bash
uv run python -c "import neuralforecast, torch, statsforecast, xgboost; print(neuralforecast.__version__, torch.__version__, statsforecast.__version__, xgboost.__version__)"
```

## Hard conventions — do not violate

- **Semicolon-delimited CSV.** [data/weatherAUS2.csv](data/weatherAUS2.csv) uses `;` as the delimiter and `"NA"` as the missing-value sentinel. The loader in [src/data.py](src/data.py) handles both. Do not switch to `,`.
- **Rain threshold = 1.0 mm.** Australian BoM definition. Lives in `config.RAIN_THRESHOLD_MM`. Changing it shifts the class balance materially.
- **Horizon is fixed at 5 days.** `config.HORIZON = 5`. The notebook reports metrics on the day-5 row only. If you predict a multi-horizon forecast, filter to `(ds - cutoff).dt.days == 5` before computing headline metrics.
- **No random splits.** Train/val/test are by absolute date in [src/config.py](src/config.py) (`TRAIN_END`, `VAL_END`, `TEST_END`). Shuffle splits silently inflate every metric on time series.
- **Global model only.** One neural instance trained on all 49 stations with `Location` as a static categorical. Don't introduce per-station models.
- **`statsforecast` uses `n_jobs=1`** in this project. Windows multiprocessing requires a `__main__` guard that Jupyter doesn't provide. Croston is fast enough single-threaded (~1 min for 49 stations × 726 windows).
- **B2C metric priority**: F2 (β=2, recall-weighted) and miss rate are the headline numbers; then Brier; then PR-AUC. Avoid accuracy — class imbalance makes it misleading.
- **XGBoost meta-learner trains only on val data** (not train), to avoid leaking the neural models' own training signal into the meta. Temporal block split inside val for early stopping (no shuffle).

## Architecture

Single-purpose modules in [src/](src/), all importable from a notebook with `from src import ...`:

| Module | Purpose |
|--------|---------|
| [`config.py`](src/config.py) | All constants: paths, schema, horizon, split dates, model & ensemble hyperparams, cache paths |
| [`data.py`](src/data.py) | Load → validate → reindex daily → long format → chronological split |
| [`forecasting.py`](src/forecasting.py) | `make_neural_models()`, `make_croston_models()`, `run_croston_rolling()`, `PersistenceBaseline`, `ClimatologyBaseline`, `select_day5`, `forecast_to_score` |
| [`hierarchy.py`](src/hierarchy.py) | `STATION_TO_STATE` mapping, `STATES`, `add_state_column()`, `bottom_up_aggregate()`, `check_mapping_total()` |
| [`ensemble.py`](src/ensemble.py) | `build_meta_features()`, `train_meta_model()`, `predict_meta()`, `feature_columns()`, `feature_importance_report()` |
| [`calibration.py`](src/calibration.py) | `IsotonicCalibrator` — maps a monotonic score → P(rain) |
| [`evaluation.py`](src/evaluation.py) | Rain-classification metrics (F2, miss rate, PR-AUC, Brier, ECE), bootstrap CIs, threshold selection (F2-optimal with base-rate fallback), per-station breakdown |
| [`viz.py`](src/viz.py) | All plots; every plot persists a PNG to `REPORTS_DIR` |

Data flow:
```
weatherAUS2.csv
  → data.load_raw() → data.reindex_daily() → data.to_long_format() → data.chronological_split()

  Branch A (cached):  NeuralForecast.cross_validation(n_windows=val+test, step_size=1, refit=False)
                      → reports/cv_df_cache.parquet  (NBEATSx, NHITS)

  Branch B (cached):  run_croston_rolling(Y_full)
                      → reports/croston_cv_cache.parquet  (6 Croston models)

  Both branches → ensemble.build_meta_features() → reports/meta_features_cache.parquet
                  (includes BottomUp aggregates via hierarchy.bottom_up_aggregate)

  → ensemble.train_meta_model() → reports/xgb_meta.json
  → IsotonicCalibrator on val for each model
  → evaluation.select_threshold() (F2-max with base-rate fallback)
  → evaluation.compute_rain_metrics() + metrics_with_ci()
  → reports/model_summary.csv + reports/forecasts/test_forecasts_h5.csv
```

## Modeling notes

- **"N-BEATS" means `NBEATSx`** (Olivares et al. 2022). Vanilla `neuralforecast.models.NBEATS` is strictly univariate and rejects `hist_exog_list`. Don't switch back — the weather covariates carry real signal.
- **MAE loss** for neural, not `DistributionLoss`. Rainfall is zero-inflated; the parametric assumption costs more than it gives. We rely on isotonic post-calibration.
- **Croston-family models are univariate** by design — they only see past rainfall. The XGBoost meta-learner is what brings the covariates back in, at the forecast origin.
- **Covariates kept**: `MinTemp, MaxTemp, Humidity9am/3pm, Pressure9am/3pm, WindSpeed9am/3pm, Temp9am/3pm`. **Dropped**: `Evaporation, Sunshine, Cloud9am, Cloud3pm` — all >30% missing. List in `config.COVARIATES`.
- **`refit=False`** for `cross_validation` on the neural side. We fit once on train, then roll forward 1 day at a time across val+test — simulates production retraining cadence and is dramatically cheaper. Croston's `cross_validation` refits every window because each Croston fit is essentially free.
- **BottomUp reconciliation** uses **mean** aggregation across stations within a state (not sum). Keeps units in mm at every level so the meta-learner sees comparable scales.
- **F2 ceiling fallback**: when F2 max <= 1.01 × trivial F2 ceiling (always-positive), `select_threshold` falls back to `threshold = base_rate`. This is the Brier-optimal cut for a weak discriminator.
- **Lag/rolling features matter more than the base forecasts**: `humidity3pm_5d_mean` is the single most important feature for the XGBoost meta-learner (gain ~50). Rolling 5-day humidity/pressure means and 7/30-day rainfall sums all clear the top 20. See `LAG_FEATURE_COLS` in [src/ensemble.py](src/ensemble.py).
- **`scale_pos_weight` is OFF (= 1.0)** for the meta-learner. We tried auto-computed `scale_pos_weight = neg/pos ≈ 3.1` and it *hurt* F2 by 3pp and miss rate by 8pp. Mechanism: the inflated probability scale shifts the F2-optimal threshold up, landing in a more precision-friendly region. The asymmetric-loss intuition you'd apply to a hand-tuned classifier doesn't survive contact with F2-max threshold selection on a well-calibrated probability output.
- **Classical statsforecast models (HistoricAverage, WindowAverage, SeasonalNaive_y/w, SeasWinAvg_y) were tried and removed.** Adding them to the meta features dropped F2 from 0.555 → 0.538 because their signal overlaps with the existing lag/rolling features. Val ROC-AUC rose (0.764→0.783) while test ROC-AUC fell (0.589→0.585) — textbook stacking overfit. Don't re-add them as meta features without also pruning lag features. The infeasible models (AutoETS, AutoCES, DynamicOptimizedTheta) were never shipped because rolling cv on daily data needs 8–13 hours each.

## Compute profile

CPU-only by default. Hyperparams in [src/config.py](src/config.py):
- Neural: `INPUT_SIZE = 60`, `MAX_STEPS = 1500`, `BATCH_SIZE = 256` — ~15 min to fit (cached after first run)
- Croston: parameter-free per model (except TSB with `alpha_d=0.2, alpha_p=0.2`) — ~1 min for the full rolling cv across 49 stations
- XGBoost: `n_estimators=400, max_depth=5, learning_rate=0.05` with `early_stopping_rounds=30` — trains in seconds

Wall-clock target: full notebook in under 25 min on a modern laptop CPU with caches; under a minute when all caches present.

For GPU on the neural side: change `config.ACCELERATOR = "gpu"` and bump `INPUT_SIZE`/`MAX_STEPS`/`BATCH_SIZE` by ~2x.

## Outputs and caches

- `reports/*.png` — figures generated by the notebook. Overwritten on each run.
- `reports/forecasts/test_forecasts_h5.csv` — per-station, per-day test predictions with columns `unique_id, ds, y_true, p_rain, model`. The deliverable for downstream consumers.
- `reports/model_summary.csv` — one row per model with F2, miss rate, PR-AUC, Brier, ECE, and bootstrap CIs.

**Caches that survive a rerun** (delete to force regeneration):
- `reports/cv_df_cache.parquet` — NBEATSx + NHITS rolling forecasts (~15 min to regen)
- `reports/croston_cv_cache.parquet` — Croston-family rolling forecasts (~1 min to regen)
- `reports/meta_features_cache.parquet` — XGBoost-ready feature frame
- `reports/xgb_meta.json` — trained XGBoost model

## What was intentionally removed (do not re-introduce)

This project was scaffolded from a generic tabular-ML template. The following was deleted on purpose:
- `src/models.py`, `src/tuning.py` (sklearn pipelines + Optuna)
- `src/explain.py` (SHAP — not meaningful for the deep models; use `ensemble.feature_importance_report` for the meta)
- `src/error_analysis.py`, `src/features.py`, `src/profiling.py` (generic tabular EDA)
- `scripts/`, `research.ipynb`
- `lightgbm`, `optuna`, `shap`, `category_encoders` from `requirements.txt`

XGBoost IS deliberately present (as the meta-learner). LightGBM is NOT — XGBoost does the same job, no need for two.

## Common tasks

- **Add a new covariate**: append to `config.COVARIATES` if missingness is <30%. Refit the neural cache. XGBoost picks it up automatically through `ensemble.build_meta_features`.
- **Re-tune decision threshold**: thresholding lives in `evaluation.select_threshold()`. F2 maximization is the default; if it collapses to "always positive", the fallback is `base_rate`. For tighter control, pass a custom `grid`.
- **Add another base model**: extend `make_neural_models()` (deep) or `make_croston_models()` (intermittent) in [src/forecasting.py](src/forecasting.py). Add the new column name to `NEURAL_MODEL_NAMES` or `CROSTON_MODEL_NAMES` in [src/ensemble.py](src/ensemble.py).
- **Change the hierarchy** (state → something else): edit `STATION_TO_STATE` in [src/hierarchy.py](src/hierarchy.py). `bottom_up_aggregate` and `add_state_column` pick up the change automatically.
- **Change the horizon**: only `config.HORIZON` — but note the day-5 filter (`h == config.HORIZON`) is the headline metric throughout the notebook and per-station logic.
- **Invalidate a cache**: delete the parquet/json file from `reports/`. The notebook regenerates it on the next run.
