"""
Numeric inputs shared by evaluator and metric APIs.

Array shapes and numeric contents are checked by the input validators. Lists
and tuples may be nested to represent survival curves and competing-risk CIFs.
"""

from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

Numeric = float | int | bool
NumericArrayLike = (
    list[Any] | tuple[Any, ...] | np.ndarray | pd.Series | pd.DataFrame | torch.Tensor
)

CensoringFeatures = np.ndarray | pd.DataFrame


class CensoringModel(Protocol):
    """A fitted model that predicts censoring survival for feature-time pairs."""

    def predict_survival_left(
        self, features: CensoringFeatures, times: np.ndarray, /
    ) -> np.ndarray:
        """
        Return G(t-|X) for each row of features at its paired time.

        Times are a one-dimensional array and may repeat or be unsorted.
        Return a one-dimensional array of probabilities in the same order.
        At a censoring jump, return survival immediately before the jump.
        """
        ...
