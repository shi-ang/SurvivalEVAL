"""Regression tests for covariate-dependent censoring weights."""

from typing import cast

import numpy as np
import pandas as pd
import pytest

from SurvivalEVAL import (
    CensoringModel,
    CompetingRisksEvaluator,
    PointEvaluator,
    SingleTimeEvaluator,
    SurvivalEvaluator,
    brier_multiple_points_cr,
    concordance,
    concordance_cr,
    concordance_cr_per_event,
    concordance_time_dependent,
    mean_error,
)
from SurvivalEVAL.nonparametric_estimator.single_event import KaplanMeier


class StratifiedKM:
    def __init__(self, groups, times, events):
        self.models = {
            label: KaplanMeier(
                times[groups == label], events[groups == label], reverse=True
            )
            for label in np.unique(groups)
        }

    def predict_survival_left(self, features, times):
        groups = np.asarray(features)[:, 0]
        probabilities = np.empty(times.size)
        for label, model in self.models.items():
            selected = groups == label
            probabilities[selected] = model.predict(times[selected], side="left")
        return probabilities


@pytest.fixture
def cohort():
    # The within-group Cartesian products make event and censoring times
    # independent given group, with exact frequencies and several time ties.
    groups = np.repeat([0, 1], 16)
    true_times = np.repeat([2, 4, 6, 8, 1, 2, 4, 5], 4)
    true_causes = np.repeat([1, 2, 1, 2, 1, 2, 2, 1], 4)
    censoring_times = np.concatenate(
        [np.tile(c, 4) for c in ([3, 9, 9, 9], [2, 2, 3, 9])]
    )
    times = np.minimum(true_times, censoring_times)
    causes = np.where(true_times <= censoring_times, true_causes, 0)
    grid = np.array([0.0, 2.0, 3.5, 4.5, 5.0, 7.0, 8.0])
    rates = np.repeat([0.09, 0.12, 0.14, 0.06, 0.75, 0.2, 0.45, 0.25], 4)
    survival = np.exp(-rates[:, None] * grid)
    cause1 = np.repeat([0.8, 0.7, 0.55, 0.3, 0.65, 0.2, 0.35, 0.5], 4)
    cifs = (1 - survival[:, None, :]) * np.column_stack([cause1, 1 - cause1])[
        :, :, None
    ]
    return groups, times, causes, true_times, true_causes, grid, survival, cifs


@pytest.mark.parametrize("conditional", [True, False])
def test_ipcw_scores_match_reference(cohort, conditional):
    groups, times, causes, true_times, true_causes, grid, survival, cifs = cohort
    target = 4.5
    # A non-default DataFrame index verifies that features are selected by position.
    features = pd.DataFrame({"group": groups if conditional else np.zeros_like(groups)})
    features.index = np.arange(len(features))[::-1] + 10
    model = StratifiedKM(features["group"].to_numpy(), times, causes > 0)
    options = {"censoring_model": model, "test_features": features}
    actual = SurvivalEvaluator(survival, grid, times, causes > 0, **options)
    actual_single = SingleTimeEvaluator(
        survival[:, 3], times, causes > 0, target, **options
    )
    actual_point = PointEvaluator(
        actual.predicted_event_times, times, causes > 0, **options
    )
    actual_cr = CompetingRisksEvaluator(cifs, grid, times, causes, **options)

    marginal = SurvivalEvaluator(survival, grid, times, causes > 0, times, causes > 0)
    if conditional:
        reference_times, reference_causes, reference_train = true_times, true_causes, {}
        reference_method, error_method = "Naive", "Uncensored"
        assert actual.brier_score(target) != pytest.approx(marginal.brier_score(target))
        assert actual.auc(target, "IPCW") != pytest.approx(marginal.auc(target, "IPCW"))
    else:
        reference_times, reference_causes = times, causes
        reference_train = {"train_event_times": times, "train_event_indicators": causes}
        reference_method, error_method = "IPCW", "IPCW-D"

    single_train = dict(reference_train)
    if single_train:
        single_train["train_event_indicators"] = reference_causes > 0
    reference = SurvivalEvaluator(
        survival, grid, reference_times, reference_causes > 0, **single_train
    )
    expected_ibs = reference.integrated_brier_score(target_times=grid)
    assert actual.integrated_brier_score(target_times=grid) == pytest.approx(
        expected_ibs
    )
    assert actual_single.brier_score() == pytest.approx(reference.brier_score(target))
    expected_auc = reference.auc(target, reference_method)
    assert actual.auroc(target, "Uno") == pytest.approx(expected_auc)
    assert actual_single.auc("IPCW") == pytest.approx(expected_auc)

    for name in ("mae", "mse", "rmse"):
        expected = getattr(reference, name)(method=error_method)
        assert getattr(actual, name)(method="IPCW-D") == pytest.approx(expected)
        assert getattr(actual_point, name)(method="IPCW-D") == pytest.approx(expected)

    expected_c = reference.concordance(method=reference_method)
    assert actual.concordance(method="Uno") == pytest.approx(expected_c)
    assert actual_point.concordance(method="IPCW") == pytest.approx(expected_c)
    risk_times = times[causes > 0]
    for risk_type in ("Survival", "Hazard"):
        expected_td = reference.concordance_time_dependent(
            method=reference_method, risks=risk_type
        )
        assert actual.concordance_time_dependent(
            method="IPCW", risks=risk_type
        ) == pytest.approx(expected_td)
        risks = (
            -actual.predict_multi_probabilities_from_curve(risk_times)
            if risk_type == "Survival"
            else actual.predict_multi_hazards_from_curve(risk_times)
        )
        assert concordance_time_dependent(
            risks, times, causes > 0, method="IPCW", **options
        ) == pytest.approx(expected_td)

    reference_cr = CompetingRisksEvaluator(
        cifs, grid, reference_times, reference_causes, **reference_train
    )
    assert actual_cr.integrated_brier_score(target_times=grid) == pytest.approx(
        reference_cr.integrated_brier_score(target_times=grid)
    )
    for cause in (1, 2):
        assert actual_cr.integrated_brier_score_per_event(
            cause, target_times=grid
        ) == pytest.approx(
            reference_cr.integrated_brier_score_per_event(cause, target_times=grid)
        )
    for controls in ("EventFree", "NotCase"):
        for reduction in ("mean", "pooled"):
            summary = {
                "reduction": reduction,
                "control_definition": controls,
                "return_details": True,
            }
            score, details = actual_cr.concordance(method="IPCW", **summary)
            expected, expected_details = reference_cr.concordance(
                method=reference_method, **summary
            )
            assert score == pytest.approx(expected)
            for key, values in expected_details.items():
                assert details[key] == pytest.approx(values)
        assert actual_cr.auroc(target, "IPCW", controls) == pytest.approx(
            reference_cr.auroc(target, reference_method, controls)
        )
        for cause in (1, 2):
            assert actual_cr.concordance_per_event(
                cause, method="IPCW", control_definition=controls
            ) == pytest.approx(
                reference_cr.concordance_per_event(
                    cause, method=reference_method, control_definition=controls
                )
            )
            assert actual_cr.auroc_per_event(
                cause, target, "IPCW", controls
            ) == pytest.approx(
                reference_cr.auroc_per_event(cause, target, reference_method, controls)
            )


class ConstantModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_survival_left(self, features, times):
        return np.broadcast_to(self.probability, times.shape)


class RecordingModel:
    def __init__(self) -> None:
        """Start with an empty record of queried feature-time pairs."""
        self.pairs: list[tuple[int, float]] = []

    def predict_survival_left(
        self, features: np.ndarray, times: np.ndarray
    ) -> np.ndarray:
        """Record a bounded batch and return constant probabilities."""
        assert 0 < times.size <= 256
        self.pairs.extend(zip(features[:, 0], times))
        return np.full(times.size, 0.5)


def test_conditional_competing_concordance_pair_weights() -> None:
    """Distinguish earlier and tied competing events from later controls."""

    class InverseLinearModel:
        def predict_survival_left(
            self, features: np.ndarray, times: np.ndarray
        ) -> np.ndarray:
            """Return inverse-linear probabilities for paired rows and times."""
            assert np.all(times < 8)
            return 1 / (1 + features[:, 0] + times)

    options = {
        "method": "IPCW",
        "ties": "All",
        "tau": 8,
        "censoring_model": InverseLinearModel(),
        "test_features": np.arange(6)[:, None],
    }
    risks = np.array([0.7, 0.8, 0.4, 0.9, 0.7, 0.1])
    times = np.array([4, 2, 4, 8, 4, 4])
    causes = np.array([1, 2, 2, 1, 0, 1])
    assert concordance_cr_per_event(
        risks, times, causes, control_definition="NotCase", **options
    ) == pytest.approx((82.5 / 470, 82.5, 470))
    assert concordance_cr_per_event(
        risks, times, causes, control_definition="EventFree", **options
    ) == pytest.approx((47.5 / 305, 47.5, 305))


@pytest.mark.parametrize("variant", ["static", "dense", "streamed"])
def test_conditional_concordance_queries_are_batched_and_shared(variant: str) -> None:
    """Query each needed subject and time once, skipping unused final anchors."""
    times = np.repeat([0.0, 1.0, 1.0, 2.0], 130)
    events = np.repeat([False, True, False, True], 130)
    model = RecordingModel()
    options = {
        "censoring_model": model,
        "test_features": np.arange(times.size)[:, None],
    }
    if variant == "static":
        result = concordance(
            np.ones(times.size), times, events, method="IPCW", **options
        )
    elif variant == "dense":
        risks = np.ones((times.size, np.count_nonzero(events)))
        result = concordance_time_dependent(
            risks, times, events, method="IPCW", **options
        )
    else:
        curves = np.broadcast_to([1.0, 0.5, 0.25], (times.size, 3))
        evaluator = SurvivalEvaluator(curves, [0.0, 1.0, 2.0], times, events, **options)
        result = evaluator.concordance_time_dependent(method="IPCW")
    assert sorted(model.pairs) == [(row, 1.0) for row in range(130, times.size)]
    total = 4 * 130 * 260
    assert result == pytest.approx((0.5, total / 2, total))


def test_conditional_concordance_on_fully_observed_data() -> None:
    """Honor explicit IPCW with a model and restore defaults on reset."""
    evaluator = SurvivalEvaluator(
        [[1, 0.4, 0.2], [1, 0.8, 0.6]],
        [0, 1, 2],
        [1, 2],
        [1, 1],
        test_features=np.ones((2, 1)),
    )
    for score in (evaluator.concordance, evaluator.concordance_time_dependent):
        evaluator.censoring_model = ConstantModel(0.5)
        assert score(method="IPCW") == pytest.approx((1, 4, 4))
        evaluator.censoring_model = ConstantModel(0)
        with pytest.raises(ValueError, match="finite and positive"):
            score(method="IPCW")
        evaluator.censoring_model = None
        assert score(method="IPCW") == pytest.approx((1, 1, 1))


def test_conditional_concordance_rejects_overflowing_pair_weights() -> None:
    """Finite inverse probabilities can overflow as products or pooled counts."""
    features = np.ones((2, 1))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite sum"):
        concordance(
            [1, 2],
            [1, 2],
            [1, 0],
            method="IPCW",
            censoring_model=ConstantModel(1e-200),
            test_features=features,
        )
    # Each cause contributes a single pair of weight 1e308.
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite sum"):
        concordance_cr(
            [[1, 0], [0, 1]],
            [1, 1],
            [1, 2],
            method="IPCW",
            reduction="pooled",
            censoring_model=ConstantModel(1e-154),
            test_features=features,
        )


def test_conditional_dense_concordance_keeps_tied_anchor_columns() -> None:
    """Use each tied event's own risk column while sharing control weights."""

    class FeatureModel:
        def predict_survival_left(
            self, features: np.ndarray, times: np.ndarray
        ) -> np.ndarray:
            """Return the probability from each queried feature row."""
            return features[:, 0]

    scores = np.array([[3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    result = concordance_time_dependent(
        scores,
        np.array([1.0, 1.0, 2.0]),
        np.ones(3),
        method="IPCW",
        censoring_model=FeatureModel(),
        test_features=np.array([[0.5], [0.25], [0.125]]),
    )
    assert result == pytest.approx((1 / 3, 16, 48))


def test_replace_and_reset_model():
    evaluator = SingleTimeEvaluator(
        [0.3, 0.5, 0.9], [2, 2, 4], [1, 0, 1], 2, [2, 2, 4], [1, 0, 1]
    )
    default = evaluator.brier_score()
    with pytest.raises(ValueError, match="test_features"):
        evaluator.censoring_model = ConstantModel(0.5)
    evaluator.test_features = np.ones((3, 1))
    evaluator.censoring_model = ConstantModel(0.5)
    assert evaluator.brier_score() == pytest.approx(2 * default)
    evaluator.censoring_model = ConstantModel(0.25)
    with pytest.raises(ValueError, match="one row per test sample"):
        evaluator.test_features = np.ones((4, 1))
    with pytest.raises(ValueError, match="test_features"):
        evaluator.test_features = None
    with pytest.raises(TypeError, match="predict_survival_left"):
        evaluator.censoring_model = cast(CensoringModel, object())
    assert evaluator.brier_score() == pytest.approx(4 * default)
    assert evaluator.brier_score(IPCW_weighted=False) == pytest.approx(default)
    evaluator.censoring_model = None
    assert evaluator.brier_score() == pytest.approx(default)


@pytest.mark.parametrize(
    "value", [0, -0.1, 1.1, np.nan, np.inf, np.nextafter(0.0, 1.0)]
)
def test_reject_invalid_censoring_probabilities(value):
    evaluator = SingleTimeEvaluator(
        [0.3, 0.5, 0.9],
        [1, 2, 4],
        [1, 0, 1],
        2,
        test_features=np.ones((3, 1)),
        censoring_model=ConstantModel(value),
    )
    with pytest.raises(ValueError, match="Censoring survival"):
        evaluator.brier_score()
    with pytest.raises(ValueError, match="Censoring survival"):
        evaluator.auc("IPCW")
    assert evaluator.auc("Naive") == 1


def test_reject_wrong_model_prediction_shape():
    class MatrixModel:
        def predict_survival_left(self, features, times):
            return np.ones((times.size, 1))

    with pytest.raises(ValueError, match="one probability"):
        mean_error(
            np.array([1.0, 1.0]),
            np.array([2.0, 3.0]),
            np.array([1, 0]),
            method="IPCW-D",
            censoring_model=MatrixModel(),
            test_features=np.zeros((2, 1)),
        )


def test_ipcw_d_queries_original_event_time():
    class TimeModel:
        def predict_survival_left(self, features, times):
            np.testing.assert_array_equal(times, [4.0])
            return np.array([0.5])

    assert (
        mean_error(
            np.array([1.0, 1.0]),
            np.array([4.0, 2.0]),
            np.array([1, 0]),
            method="IPCW-D",
            truncation_time=3.0,
            censoring_model=TimeModel(),
            test_features=np.zeros((2, 1)),
        )
        == 2.0
    )


def test_conditional_queries_are_bounded_and_shared():
    model = RecordingModel()
    times = np.repeat([1.0, 5.0, 6.0, 0.0], 130)
    causes = np.repeat([1, 2, 0, 0], 130)
    rows = np.arange(times.size)
    horizons = np.linspace(1.5, 4.5, 65)[::-1]
    predictions = np.full((times.size, 2, horizons.size), 0.3)
    scores = brier_multiple_points_cr(
        predictions,
        times,
        causes,
        None,
        None,
        horizons,
        censoring_model=model,
        test_features=rows[:, None],
    )
    # One early event contributes across all horizons. The late event and
    # late censoring contribute as controls, and early censoring contributes zero.
    expected_pairs = {(row, 1.0) for row in rows[:130]}
    expected_pairs.update(
        (row, horizon) for row in rows[130:390] for horizon in horizons
    )
    assert len(model.pairs) == len(expected_pairs)
    assert set(model.pairs) == expected_pairs
    expected = 2 * ((0.7**2 + 0.3**2) / 2 + 2 * 0.3**2) / 4
    np.testing.assert_allclose(scores, expected)
