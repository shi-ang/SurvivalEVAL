"""Shared censoring model properties for right-censored evaluators."""

import numpy as np

from SurvivalEVAL.evaluations._censoring import (
    _check_test_features,
    _validate_censoring_inputs,
)
from SurvivalEVAL.evaluations.custom_types import CensoringFeatures, CensoringModel


class _WithCensoringModel:
    event_times: np.ndarray
    train_event_times: np.ndarray | None
    train_event_indicators: np.ndarray | None
    _censoring_model: CensoringModel | None = None
    _test_features: CensoringFeatures | None = None

    @property
    def censoring_model(self) -> CensoringModel | None:
        """Fitted conditional censoring model. Assign None to use reverse Kaplan–Meier."""
        return self._censoring_model

    @censoring_model.setter
    def censoring_model(self, model: CensoringModel | None) -> None:
        if model is not None:
            _validate_censoring_inputs(model, self.test_features)
        self._censoring_model = model

    @property
    def test_features(self) -> CensoringFeatures | None:
        """Covariate rows in the same order as the test outcomes."""
        return self._test_features

    @test_features.setter
    def test_features(self, features: CensoringFeatures | None) -> None:
        _check_test_features(features, self.event_times.size)
        if self.censoring_model is not None:
            _validate_censoring_inputs(self.censoring_model, features)
        self._test_features = features

    def _error_trainset(self, method_name: str) -> None:
        """
        Require training outcomes for a metric that estimates censoring or event distributions.

        Parameters
        ----------
        method_name : str
            Metric name to include in the missing-training-data error.

        Raises
        ------
        TypeError
            If the training outcomes required by the metric are unavailable.
        """
        if self.train_event_times is None or self.train_event_indicators is None:
            raise TypeError(
                "Train set information is missing. "
                f"Evaluator cannot perform {method_name} evaluation."
            )
