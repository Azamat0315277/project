"""Probability calibration via isotonic regression.

`IsotonicCalibrator` maps raw rain probabilities (e.g. Poisson tail integrals
from neuralforecast) onto well-calibrated probabilities using a validation set.
Isotonic is non-parametric and consistently better than Platt scaling on
imbalanced binary tasks.
"""
from __future__ import annotations
import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    """Thin wrapper around sklearn IsotonicRegression with fit/transform API."""

    def __init__(self) -> None:
        self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.fitted = False

    def fit(self, raw_prob: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        raw_prob = np.asarray(raw_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        mask = ~np.isnan(raw_prob) & ~np.isnan(y_true)
        self.model.fit(raw_prob[mask], y_true[mask])
        self.fitted = True
        return self

    def transform(self, raw_prob: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("IsotonicCalibrator must be fit before transform")
        raw_prob = np.asarray(raw_prob, dtype=float)
        out = np.empty_like(raw_prob)
        mask = ~np.isnan(raw_prob)
        out[mask] = self.model.transform(raw_prob[mask])
        out[~mask] = np.nan
        return out

    def fit_transform(self, raw_prob: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        return self.fit(raw_prob, y_true).transform(raw_prob)
