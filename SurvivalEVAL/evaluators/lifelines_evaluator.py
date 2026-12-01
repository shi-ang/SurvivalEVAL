"""Adapter for lifelines survival predictions."""

from __future__ import annotations

from abc import ABC

import pandas as pd

from SurvivalEVAL.evaluations.custom_types import (
    CensoringFeatures,
    CensoringModel,
    NumericArrayLike,
)

from .pycox_evaluator import PycoxEvaluator


class LifelinesEvaluator(PycoxEvaluator, ABC):
    def __init__(
        self,
        surv: pd.DataFrame,
        event_times: NumericArrayLike,
        event_indicators: NumericArrayLike,
        train_event_times: NumericArrayLike | None = None,
        train_event_indicators: NumericArrayLike | None = None,
        predict_time_method: str = "Median",
        interpolation: str = "Linear",
        *,
        censoring_model: CensoringModel | None = None,
        test_features: CensoringFeatures | None = None,
    ) -> None:
        """
        Evaluator for survival models in Lifelines packages.

        Parameters
        ----------
        surv : pd.DataFrame, shape = (n_time_points, n_samples)
            Predicted survival curves for the testing samples
        event_times : NumericArrayLike, shape = (n_samples,)
            Event times for the testing samples.
        event_indicators : NumericArrayLike, shape = (n_samples,)
            Binary event indicators for the testing samples: 1 denotes an
            observed event and 0 denotes a censored observation.
        train_event_times : NumericArrayLike, shape = (n_samples,), optional
            Event times for the training samples.
        train_event_indicators : NumericArrayLike, shape = (n_samples,), optional
            Binary event indicators for the training samples: 1 denotes an
            observed event and 0 denotes a censored observation.
        predict_time_method : str, default="Median"
            The method used to calculate the predicted event time. Options: "Median" (default), "Mean" and "RMST".
        interpolation : str, default="Linear"
            The interpolation method used to calculate the predicted event time.
            Options: "Linear" (default), "Pchip".
        censoring_model : CensoringModel | None, default=None
            Fitted model for conditional IPCW. None uses reverse Kaplan–Meier.
        test_features : ndarray | DataFrame | None, default=None
            Test covariates in outcome order, required with a fitted censoring model.
        """
        super().__init__(
            surv,
            event_times,
            event_indicators,
            train_event_times,
            train_event_indicators,
            predict_time_method,
            interpolation,
            censoring_model=censoring_model,
            test_features=test_features,
        )
