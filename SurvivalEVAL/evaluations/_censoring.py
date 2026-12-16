"""Validation and paired predictions for conditional IPCW."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd

from SurvivalEVAL.evaluations.custom_types import CensoringFeatures, CensoringModel
from SurvivalEVAL.evaluations.util import _inverse_censoring_weights

_WeightPredictor = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _check_test_features(
    test_features: CensoringFeatures | None, n_samples: int
) -> None:
    if test_features is None:
        return
    if not isinstance(test_features, (np.ndarray, pd.DataFrame)):
        raise TypeError("test_features must be a NumPy array or pandas DataFrame.")
    if test_features.ndim != 2 or test_features.shape[0] != n_samples:
        raise ValueError("test_features must be 2D with one row per test sample.")


def _validate_censoring_inputs(
    model: CensoringModel, test_features: CensoringFeatures | None
) -> CensoringFeatures:
    if not callable(getattr(model, "predict_survival_left", None)):
        raise TypeError("censoring_model must implement predict_survival_left.")
    if test_features is None:
        raise ValueError("test_features are required with a censoring_model.")
    return test_features


def _conditional_weights(
    model: CensoringModel,
    features: CensoringFeatures,
    rows: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    weights = np.empty(times.size, dtype=float)
    for start in range(0, times.size, 256):
        batch = slice(start, start + 256)
        indices = rows[batch]
        feature_rows = (
            features.iloc[indices]
            if isinstance(features, pd.DataFrame)
            else features[indices]
        )
        probabilities = np.asarray(
            model.predict_survival_left(feature_rows, times[batch])
        )
        if probabilities.shape != indices.shape:
            raise ValueError(
                "Censoring survival must have one probability per feature-time pair."
            )
        if probabilities.dtype.kind not in "buif" or np.any(probabilities > 1):
            raise ValueError(
                "Censoring survival must contain real probabilities in (0, 1]."
            )
        with np.errstate(over="ignore"):
            weights[batch] = _inverse_censoring_weights(
                probabilities.astype(float, copy=False)
            )
    if not np.all(np.isfinite(weights)):
        raise ValueError("Censoring survival is too small to yield finite weights.")
    return weights


def _conditional_weight_predictor(
    model: CensoringModel, test_features: CensoringFeatures | None, n_samples: int
) -> _WeightPredictor:
    features = _validate_censoring_inputs(model, test_features)
    _check_test_features(features, n_samples)
    return partial(_conditional_weights, model, features)
