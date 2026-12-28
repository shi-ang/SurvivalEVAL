import tracemalloc

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from SurvivalEVAL.evaluations.calibration import km_calibration
from SurvivalEVAL.evaluations.calibration.distributional import ksd_calibration
from SurvivalEVAL.evaluations.calibration.single_time import one_calibration
from SurvivalEVAL.evaluations.util import predict_prob_from_curve
from SurvivalEVAL.evaluators import (
    IntervalCenEvaluator,
    LifelinesEvaluator,
    PointEvaluator,
    PycoxEvaluator,
    ScikitSurvivalEvaluator,
    SingleTimeEvaluator,
    SurvivalEvaluator,
)


class _StepFunction:
    def __init__(self, times, probabilities):
        self.x = np.asarray(times)
        self.y = np.asarray(probabilities)


def _sample_interval_data(rng: np.random.Generator, n_samples: int):
    for _ in range(100):
        rates = rng.uniform(0.05, 0.2, size=n_samples)
        event_times = rng.exponential(scale=1.0 / rates)
        censor_times = rng.exponential(scale=12.0, size=n_samples)
        indicators = event_times <= censor_times
        if indicators.any() and (~indicators).any():
            observed = np.minimum(event_times, censor_times)
            return rates, observed, indicators
    raise RuntimeError(
        "Failed to generate interval data with both events and censoring."
    )


def test_survival_evaluator_reuses_compatible_read_only_inputs():
    pred_survs = np.array([[1.0, 0.8, 0.5], [1.0, 0.7, 0.4]], dtype=np.float32)
    time_coordinates = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    event_times = np.array([1.0, 2.0], dtype=np.float32)
    event_indicators = np.array([True, False])
    for values in (pred_survs, time_coordinates, event_times, event_indicators):
        values.flags.writeable = False

    evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_coordinates,
        event_times=event_times,
        event_indicators=event_indicators,
    )

    assert evaluator.pred_survs is pred_survs
    assert evaluator.time_coordinates is time_coordinates
    assert evaluator.event_times is event_times
    assert evaluator.event_indicators is event_indicators
    np.testing.assert_allclose(
        evaluator.predict_probability_from_curve(1.0), [0.8, 0.7]
    )


@pytest.mark.parametrize("evaluator_class", [PycoxEvaluator, LifelinesEvaluator])
def test_dataframe_evaluators_preserve_curves_and_metric_values(
    evaluator_class: type[PycoxEvaluator],
) -> None:
    """Check DataFrame orientation and scores without training an external model."""
    predictions = pd.DataFrame(
        np.array([[1.0, 1.0], [0.8, 0.7], [0.5, 0.4]], dtype=np.float32),
        index=np.array([0.0, 1.0, 2.0], dtype=np.float32),
    )

    evaluator = evaluator_class(
        predictions,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([True, False]),
    )

    assert np.shares_memory(evaluator.pred_survs, predictions.to_numpy(copy=False))
    assert evaluator.pred_survs.dtype == np.float32
    np.testing.assert_allclose(evaluator.pred_survs, [[1, 0.8, 0.5], [1, 0.7, 0.4]])
    np.testing.assert_allclose(evaluator.predicted_event_times, [2, 5 / 3])
    np.testing.assert_allclose(
        evaluator.predict_probability_from_curve(1.5), [0.65, 0.55]
    )
    assert evaluator.brier_score(target_time=1.5, IPCW_weighted=False) == pytest.approx(
        0.3125
    )


def test_pycox_evaluator_does_not_mutate_dataframe_when_clipping():
    predictions = pd.DataFrame(
        np.array([[1.0, 1.0], [0.8, 0.7], [0.5, -1e-6]], dtype=np.float32),
        index=np.array([0.0, 1.0, 2.0], dtype=np.float32),
    )
    original = predictions.copy()

    evaluator = PycoxEvaluator(
        predictions,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([True, False]),
    )

    pd.testing.assert_frame_equal(predictions, original)
    assert evaluator.pred_survs[1, -1] == 0


def test_point_and_single_time_setters_use_input_conversion_contract():
    event_times = np.array([1.0, 2.0], dtype=np.float32)
    event_indicators = np.array([True, False])
    point_predictions = np.array([1.5, 2.5], dtype=np.float32)
    probability_predictions = np.array([0.8, 0.6], dtype=np.float32)
    point_predictions.flags.writeable = False
    probability_predictions.flags.writeable = False

    point_evaluator = PointEvaluator(point_predictions, event_times, event_indicators)
    probability_evaluator = SingleTimeEvaluator(
        probability_predictions, event_times, event_indicators
    )

    assert point_evaluator.pred_times is point_predictions
    assert probability_evaluator.pred_probs is probability_predictions

    point_evaluator.pred_times = [2, 3]
    probability_evaluator.pred_probs = [0, 1]
    assert point_evaluator.pred_times.dtype == np.float64
    assert probability_evaluator.pred_probs.dtype == np.float64

    with pytest.raises(ValueError, match="same shape"):
        point_evaluator.pred_times = [1]
    with pytest.raises(ValueError, match="same shape"):
        probability_evaluator.pred_probs = [0.5]


@pytest.fixture
def evaluator_data():
    rng = np.random.default_rng(42)
    n_test = 80
    n_train = 120
    time_grid = np.linspace(0.0, 25.0, 80)

    _train_rates, train_times, train_indicators = _sample_interval_data(rng, n_train)
    test_rates, test_times, test_indicators = _sample_interval_data(rng, n_test)

    pred_rates = test_rates * rng.uniform(0.8, 1.2, size=n_test)
    surv_curves = np.exp(-np.outer(pred_rates, time_grid))
    surv_curves = np.clip(surv_curves, 1e-8, 1.0)

    evaluator = SurvivalEvaluator(
        pred_survs=surv_curves,
        time_coordinates=time_grid,
        event_times=test_times,
        event_indicators=test_indicators,
        train_event_times=train_times,
        train_event_indicators=train_indicators,
        predict_time_method="Median",
    )

    return {
        "evaluator": evaluator,
        "time_grid": time_grid,
        "n_test": n_test,
        "train_times": train_times,
        "train_indicators": train_indicators,
        "test_times": test_times,
        "test_indicators": test_indicators,
    }


def test_prediction_utilities(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    n_test = evaluator_data["n_test"]

    single_prob = evaluator.predict_probability_from_curve(8.0)
    assert single_prob.shape == (n_test,)

    per_sample_times = np.linspace(4.0, 12.0, n_test)
    per_sample_prob = evaluator.predict_probability_from_curve(per_sample_times)
    assert per_sample_prob.shape == (n_test,)

    target_grid = np.array([2.0, 6.0, 10.0])
    multi_probs = evaluator.predict_multi_probabilities_from_curve(target_grid)
    assert multi_probs.shape == (n_test, target_grid.size)

    intervals = evaluator.predict_interval(cov_level=0.8)
    assert intervals.shape == (n_test, 2)
    assert np.all(intervals[:, 0] <= intervals[:, 1])

    quantile_intervals = evaluator.predict_interval(quantile_range=(0.1, 0.9))
    np.testing.assert_allclose(quantile_intervals, intervals)


def test_predict_probability_from_curve_rejects_invalid_target_times(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    n_test = evaluator_data["n_test"]

    with pytest.raises(ValueError, match="non-negative"):
        evaluator.predict_probability_from_curve(-0.1)

    with pytest.raises(ValueError, match="same length"):
        evaluator.predict_probability_from_curve(np.ones(n_test - 1))

    with pytest.raises(ValueError, match="1-D array"):
        evaluator.predict_probability_from_curve(np.ones((n_test, 1)))


def test_multi_curve_prediction_methods_reject_invalid_target_times(evaluator_data):
    evaluator = evaluator_data["evaluator"]

    with pytest.raises(ValueError, match="non-negative"):
        evaluator.predict_multi_probabilities_from_curve(np.array([1.0, -0.1]))

    with pytest.raises(ValueError, match="1-D array"):
        evaluator.predict_multi_probabilities_from_curve(np.array([[1.0, 2.0]]))

    with pytest.raises(ValueError, match="non-negative"):
        evaluator.predict_multi_hazards_from_curve(np.array([1.0, -0.1]))

    with pytest.raises(ValueError, match="1-D array"):
        evaluator.predict_multi_hazards_from_curve(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("layout", ["shared_times", "shared_curve", "per_sample"])
@pytest.mark.parametrize("interpolation", ["Linear", "Pchip"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multi_curve_predictions_match_individual_curves(
    layout: str,
    interpolation: str,
    dtype: type,
) -> None:
    """Preserve row alignment, dtype, target order, and finite and infinite tails."""
    curves = np.array([[1, 0.7, 0.4], [1, 1, 1]], dtype=dtype)
    times = np.array([[0, 2, 4], [0, 3, 6]], dtype=dtype)
    if layout == "shared_times":
        times = times[0]
    elif layout == "shared_curve":
        curves = curves[0]
    for values in (curves, times):
        values.flags.writeable = False
    evaluator = SurvivalEvaluator(
        curves, times, [1, 2], [1, 1], interpolation=interpolation
    )
    targets = np.array([np.inf, 0, 0.5, 2, 5, 2, 20, np.inf])
    sample_curves, sample_times = np.broadcast_arrays(curves, times)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        expected = np.array(
            [
                [
                    predict_prob_from_curve(curve, grid, target, interpolation)
                    for target in targets
                ]
                for curve, grid in zip(sample_curves, sample_times)
            ],
            dtype=dtype,
        )
        actual = evaluator.predict_multi_probabilities_from_curve(targets)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected)


def test_predict_multi_hazards_from_curve_uses_grid_intervals_not_target_order():
    time_grid = np.array([0.0, 1.0, 3.0])
    pred_survs = np.array(
        [
            [1.0, 0.8, 0.4],
            [1.0, 0.5, 0.25],
        ]
    )
    evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_grid,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 1]),
    )

    target_times = np.array([3.0, 1.0, 1.0, 2.0])
    hazards = evaluator.predict_multi_hazards_from_curve(target_times)

    expected_first_interval = -np.log(pred_survs[:, 1] / pred_survs[:, 0])
    expected_second_interval = -np.log(pred_survs[:, 2] / pred_survs[:, 1]) / 2.0
    expected = np.column_stack(
        [
            expected_second_interval,
            expected_first_interval,
            expected_first_interval,
            expected_second_interval,
        ]
    )

    np.testing.assert_allclose(hazards, expected)


def test_predict_multi_hazards_from_curve_supports_per_sample_time_grids():
    shared_curve = np.array([1.0, 0.8, 0.4])
    per_sample_grids = np.array(
        [
            [0.0, 1.0, 3.0],
            [0.0, 2.0, 4.0],
        ]
    )
    evaluator = SurvivalEvaluator(
        pred_survs=shared_curve,
        time_coordinates=per_sample_grids,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 1]),
    )

    hazards = evaluator.predict_multi_hazards_from_curve(np.array([1.0, 3.0]))

    expected = np.array(
        [
            [-np.log(0.8), -np.log(0.4 / 0.8) / 2.0],
            [-np.log(0.8) / 2.0, -np.log(0.4 / 0.8) / 2.0],
        ]
    )

    np.testing.assert_allclose(hazards, expected)


def test_survival_evaluator_rejects_prediction_row_count_mismatch():
    with pytest.raises(ValueError, match="prediction rows"):
        SurvivalEvaluator(
            pred_survs=np.ones((3, 3)),
            time_coordinates=np.array([0.0, 1.0, 2.0]),
            event_times=np.array([1.0, 2.0]),
            event_indicators=np.array([1, 0]),
        )


def test_survival_evaluator_rejects_time_coordinate_row_count_mismatch():
    with pytest.raises(ValueError, match="prediction rows"):
        SurvivalEvaluator(
            pred_survs=np.array([1.0, 0.8, 0.5]),
            time_coordinates=np.array(
                [
                    [0.0, 1.0, 2.0],
                    [0.0, 1.5, 3.0],
                    [0.0, 2.0, 4.0],
                ]
            ),
            event_times=np.array([1.0, 2.0]),
            event_indicators=np.array([1, 0]),
        )


def test_survival_evaluator_rejects_nonincreasing_time_coordinates():
    with pytest.raises(ValueError, match="strictly increasing"):
        SurvivalEvaluator(
            pred_survs=np.array([[1.0, 0.8, 0.5]]),
            time_coordinates=np.array([0.0, 2.0, 1.0]),
            event_times=np.array([1.0]),
            event_indicators=np.array([1]),
        )


def test_survival_evaluator_rejects_survival_probabilities_outside_unit_interval():
    with pytest.raises(ValueError, match="between 0 and 1"):
        SurvivalEvaluator(
            pred_survs=np.array([[1.0, 1.2, 0.5]]),
            time_coordinates=np.array([0.0, 1.0, 2.0]),
            event_times=np.array([1.0]),
            event_indicators=np.array([1]),
        )


def test_survival_evaluator_rejects_increasing_survival_probabilities():
    with pytest.raises(ValueError, match="nonincreasing"):
        SurvivalEvaluator(
            pred_survs=np.array([[1.0, 0.7, 0.8]]),
            time_coordinates=np.array([0.0, 1.0, 2.0]),
            event_times=np.array([1.0]),
            event_indicators=np.array([1]),
        )


def test_predict_interval_accepts_matching_quantile_range_and_coverage_level(
    evaluator_data,
):
    evaluator = evaluator_data["evaluator"]

    combined_intervals = evaluator.predict_interval(
        quantile_range=(0.1, 0.9), cov_level=0.8
    )
    quantile_intervals = evaluator.predict_interval(quantile_range=(0.1, 0.9))

    np.testing.assert_allclose(combined_intervals, quantile_intervals)


def test_predict_interval_rejects_mismatched_quantile_range_and_coverage_level(
    evaluator_data,
):
    evaluator = evaluator_data["evaluator"]

    with pytest.raises(ValueError, match="must equal"):
        evaluator.predict_interval(quantile_range=(0.1, 0.8), cov_level=0.8)


def test_scikit_survival_evaluator_handles_all_one_curves():
    curves = [
        _StepFunction([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
        _StepFunction([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
    ]

    evaluator = ScikitSurvivalEvaluator(
        surv=curves,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 1]),
    )

    np.testing.assert_allclose(evaluator.pred_survs[:, -1], 0.99)
    assert np.all(np.isfinite(evaluator.predicted_event_times))


def test_scikit_survival_evaluator_preserves_float32_inputs():
    curves = [
        _StepFunction(
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([0.9, 0.7, 0.4], dtype=np.float32),
        ),
        _StepFunction(
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([0.8, 0.6, 0.3], dtype=np.float32),
        ),
    ]

    evaluator = ScikitSurvivalEvaluator(
        surv=curves,
        event_times=np.array([1.0, 2.0], dtype=np.float32),
        event_indicators=np.array([True, False]),
    )

    assert evaluator.pred_survs.dtype == np.float32
    assert evaluator.time_coordinates.dtype == np.float32


def test_scikit_survival_evaluator_preserves_mixed_batch_repair():
    curves = [
        _StepFunction([1.0, 2.0, 3.0], [1.0, 0.9, 0.8]),
        _StepFunction([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]),
    ]

    evaluator = ScikitSurvivalEvaluator(
        surv=curves,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 1]),
    )

    assert np.isclose(evaluator.pred_survs[0, -1], 0.8)
    assert np.isclose(evaluator.pred_survs[1, -1], 0.99)


def test_pchip_with_2d_zero_based_grids_does_not_get_duplicate_zeros():
    time_coordinates = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.5, 2.5, 4.0],
        ]
    )
    pred_survs = np.array(
        [
            [0.9, 0.7, 0.4, 0.1],
            [0.8, 0.6, 0.3, 0.1],
        ]
    )

    evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_coordinates,
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 1]),
        predict_time_method="Mean",
        interpolation="Pchip",
    )

    np.testing.assert_allclose(evaluator.time_coordinates, time_coordinates)
    assert np.all(np.diff(evaluator.time_coordinates, axis=1) > 0)
    assert np.all(np.isfinite(evaluator.predicted_event_times))


def test_survival_evaluator_concordance_forwards_tau():
    time_grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    pred_survs = np.array(
        [
            [1.0, 0.5, 0.0, 0.0, 0.0],
            [1.0, 0.75, 0.5, 0.0, 0.0],
            [1.0, 0.8, 0.7, 0.5, 0.0],
            [1.0, 0.9, 0.8, 0.7, 0.5],
        ]
    )
    evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_grid,
        event_times=np.array([1.0, 2.0, 3.0, 4.0]),
        event_indicators=np.array([1, 1, 1, 1]),
    )

    c_index, concordant, total = evaluator.concordance(tau=2.0)

    assert np.isclose(c_index, 1.0)
    assert np.isclose(concordant, 3.0)
    assert np.isclose(total, 3.0)


@pytest.mark.parametrize("method", ["Margin", "Uno", "IPCW"])
def test_survival_evaluator_concordance_train_required_methods_need_training_data(
    method,
):
    evaluator = SurvivalEvaluator(
        pred_survs=np.array(
            [
                [1.0, 0.5, 0.2],
                [1.0, 0.7, 0.4],
                [1.0, 0.8, 0.6],
            ]
        ),
        time_coordinates=np.array([0.0, 1.0, 2.0]),
        event_times=np.array([1.0, 2.0, 3.0]),
        event_indicators=np.array([1, 0, 1]),
    )

    with pytest.raises(TypeError, match="Train set information is missing"):
        evaluator.concordance(method=method)


def test_default_brier_score_without_training_data():
    time_grid = np.array([0.0, 1.0, 2.0, 4.0])
    pred_survs = np.array(
        [
            [1.0, 0.8, 0.5, 0.2],
            [1.0, 0.7, 0.4, 0.1],
            [1.0, 0.9, 0.6, 0.3],
        ]
    )
    event_times = np.array([1.0, 2.0, 3.0])

    censored_evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_grid,
        event_times=event_times,
        event_indicators=np.array([1, 0, 1]),
    )
    uncensored_evaluator = SurvivalEvaluator(
        pred_survs=pred_survs,
        time_coordinates=time_grid,
        event_times=event_times,
        event_indicators=np.ones(event_times.shape[0]),
    )

    for evaluator in (censored_evaluator, uncensored_evaluator):
        assert np.isfinite(evaluator.brier_score(target_time=None, IPCW_weighted=False))
    with pytest.raises(TypeError, match="Train set information is missing"):
        censored_evaluator.brier_score(target_time=None)
    with pytest.raises(TypeError, match="Train set information is missing"):
        censored_evaluator.brier_score(target_time=None, IPCW_weighted=True)
    plain = uncensored_evaluator.brier_score(target_time=None, IPCW_weighted=False)
    assert uncensored_evaluator.brier_score(target_time=None) == pytest.approx(plain)
    assert uncensored_evaluator.brier_score(
        target_time=None, IPCW_weighted=True
    ) == pytest.approx(plain)


def test_integrated_brier_score(evaluator_data):
    evaluator = evaluator_data["evaluator"]

    ibs_ipcw = evaluator.integrated_brier_score(num_points=10, IPCW_weighted=True)
    assert np.isfinite(ibs_ipcw)

    explicit_grid = np.linspace(2.0, 14.0, 6)
    ibs_naive = evaluator.integrated_brier_score(
        target_times=explicit_grid, IPCW_weighted=False
    )
    assert np.isfinite(ibs_naive)

    with pytest.raises(ValueError):
        evaluator.integrated_brier_score(
            num_points=5, target_times=np.array([1.0, 2.0, 3.0])
        )


def test_error_metrics(evaluator_data):
    evaluator = evaluator_data["evaluator"]

    mae_hinge = evaluator.mae(method="Hinge", weighted=False)
    mae_margin = evaluator.mae(method="Margin")
    mse_ipcwt = evaluator.mse(method="IPCW-T")
    mse_pseudo = evaluator.mse(method="Pseudo_obs")
    rmse_pseudo = evaluator.rmse(method="Pseudo_obs")

    for value in [mae_hinge, mae_margin, mse_ipcwt, mse_pseudo, rmse_pseudo]:
        assert np.isfinite(value)
        assert value >= 0

    assert np.isclose(rmse_pseudo, np.sqrt(mse_pseudo), atol=1e-6)


def test_calibration_metrics(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    target_time = 8.0

    one_p, one_details = evaluator.one_calibration(
        target_time=target_time, num_bins=5, return_details=True
    )
    assert np.isnan(one_p)
    assert 0 in one_details["variances"]
    assert "observed_probabilities" in one_details
    hist_fig, _ = one_details["histogram_plot"]
    pp_fig, _ = one_details["pp_plot"]
    plt.close(hist_fig)
    plt.close(pp_fig)

    ici_summary = evaluator.integrated_calibration_index(
        target_time=target_time, draw_figure=False
    )
    assert "ICI" in ici_summary

    d_p, d_details = evaluator.d_calibration(num_bins=6, return_details=True)
    assert np.isfinite(d_p)
    assert "histogram" in d_details
    d_hist_fig, _ = d_details["histogram_plot"]
    d_pp_fig, _ = d_details["pp_plot"]
    plt.close(d_hist_fig)
    plt.close(d_pp_fig)

    ksd_p, ksd_details = evaluator.ksd_calibration(
        return_details=True, n_resamples=199, seed=14
    )
    assert np.isfinite(ksd_p)
    assert "figure" in ksd_details
    predicted = evaluator.predict_probability_from_curve(evaluator.event_times)
    expected_support = np.r_[0.0, np.unique(np.r_[0.0, 1.0 - predicted]), 1.0]
    assert ksd_calibration(
        predicted, evaluator.event_indicators, n_resamples=199, seed=14
    ) == (
        ksd_p,
        ksd_details["statistics"],
    )
    np.testing.assert_allclose(
        ksd_details["empirical_distribution"][0], expected_support
    )
    ksd_fig, _ = ksd_details["figure"]
    plt.close(ksd_fig)


def test_uncensored_one_calibration_uses_filtered_bin_size():
    p_value, statistic, observed, expected = one_calibration(
        preds=np.array([0.9, 0.8, 0.6, 0.5, 0.3, 0.2]),
        event_time=np.array([1.0, 0.5, 3.0, 4.0, 5.0, 6.0]),
        event_indicator=np.array([1, 0, 1, 1, 1, 1]),
        target_time=2.0,
        num_bins=3,
        method="Uncensored",
        adjust_variance=False,
    )

    assert np.isfinite(p_value)
    assert np.isclose(statistic, 29 / 9)
    np.testing.assert_allclose(observed, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(expected, [0.9, 0.55, 0.25])


def test_h_statistic_one_calibration_includes_prediction_one():
    p_value, statistic, observed, expected = one_calibration(
        preds=np.array([0.1, 0.4, 0.7, 1.0]),
        event_time=np.full(4, 2.0),
        event_indicator=np.ones(4, dtype=int),
        target_time=1.0,
        num_bins=3,
        binning_strategy="H",
        adjust_variance=False,
        method="Uncensored",
    )

    assert np.isfinite(p_value)
    assert np.isfinite(statistic)
    np.testing.assert_allclose(observed, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(expected, [0.1, 0.4, 0.85])


def test_residuals_and_km_calibration(evaluator_data):
    evaluator = evaluator_data["evaluator"]

    residuals = evaluator.residuals(method="CoxSnell")
    assert residuals.shape[0] == evaluator_data["n_test"]

    km_cal = evaluator.km_calibration(draw_figure=False)
    assert np.isfinite(km_cal)


def test_calibration_metrics_support_shared_curve_with_per_sample_grids():
    shared_curve = np.array([1.0, 0.8, 0.45, 0.1])
    per_sample_grids = np.array(
        [
            [0.0, 1.0, 2.0, 4.0],
            [0.0, 0.5, 2.5, 5.0],
            [0.0, 1.5, 3.0, 6.0],
            [0.0, 0.75, 1.75, 3.5],
        ]
    )
    event_times = np.array([1.2, 2.0, 3.5, 2.7])
    event_indicators = np.array([1, 0, 1, 1])

    shared_curve_evaluator = SurvivalEvaluator(
        pred_survs=shared_curve,
        time_coordinates=per_sample_grids,
        event_times=event_times,
        event_indicators=event_indicators,
    )
    expanded_curve_evaluator = SurvivalEvaluator(
        pred_survs=np.tile(shared_curve, (event_times.size, 1)),
        time_coordinates=per_sample_grids,
        event_times=event_times,
        event_indicators=event_indicators,
    )

    shared_km_cal = shared_curve_evaluator.km_calibration()
    shared_auprc = shared_curve_evaluator.auprc(n_quad=64)

    assert np.isfinite(shared_km_cal)
    assert 0.0 <= shared_auprc <= 1.0
    assert np.isclose(shared_km_cal, expanded_curve_evaluator.km_calibration())
    assert np.isclose(shared_auprc, expanded_curve_evaluator.auprc(n_quad=64))


@pytest.mark.parametrize("interpolation", ["Linear", "Pchip"])
def test_km_calibration_uses_linear_tail_beyond_the_time_grid(interpolation):
    grid = np.array([0.0, 1.0, 2.0])
    event_times = np.array([1.0, 2.0, 3.0, 4.0])
    event_indicators = np.ones(4)

    # The line through (0, 1) and (2, 0.5) gives S(3) = 0.25 and S(4) = 0.
    # KM is 0.75, 0.5, 0.25, 0, so only t = 1 differs, by 0.05.
    score = km_calibration(
        np.array([1.0, 0.8, 0.5]),
        grid,
        event_times,
        event_indicators,
        interpolation_method=interpolation,
    )
    assert score == pytest.approx(0.05**2 / 4)

    # Each subject has its own tail: 0.25 and 0 at t = 3, then 0 at t = 4.
    # The average curve is 0.6, 0.3, 0.125, 0 at the event times.
    survival = np.array([[1.0, 0.8, 0.5], [1.0, 0.4, 0.1]] * 2)
    for time_coordinates in (grid, np.tile(grid, (4, 1))):
        evaluator = SurvivalEvaluator(
            survival,
            time_coordinates,
            event_times,
            event_indicators,
            interpolation=interpolation,
        )
        expected = (0.15**2 + 0.2**2 + 0.125**2) / 4
        assert evaluator.km_calibration() == pytest.approx(expected)
        assert evaluator.km_calibration(batch_size=3) == pytest.approx(expected)


@pytest.mark.parametrize("interpolation", ["Linear", "Pchip"])
def test_km_calibration_keeps_predicted_survival_at_time_zero(interpolation):
    grid = np.array([0.0, 2.0])
    survival = np.array([[0.8, 0.4]] * 2)

    # The average curve is 0.8, 0.6, 0.4 and KM is 1, 0.5, 0 at t = 0, 1, 2.
    for time_coordinates in (grid, np.tile(grid, (2, 1))):
        evaluator = SurvivalEvaluator(
            survival,
            time_coordinates,
            np.array([1.0, 2.0]),
            np.ones(2),
            interpolation=interpolation,
        )
        expected = ((0.2**2 + 0.1**2) / 2 + (0.1**2 + 0.4**2) / 2) / 2
        assert evaluator.km_calibration() == pytest.approx(expected)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, np.bool_(True)])
def test_km_calibration_rejects_invalid_batch_size(
    evaluator_data: dict,
    batch_size: object,
) -> None:
    """Require a positive integer number of curves per batch."""
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        evaluator_data["evaluator"].km_calibration(batch_size=batch_size)


@pytest.mark.parametrize(("n_samples", "batch_size"), [(2000, 256), (256, 16)])
def test_km_calibration_does_not_store_all_curves_at_all_event_times(
    n_samples: int,
    batch_size: int,
) -> None:
    """Match the full-matrix score while keeping peak memory below its size."""
    grid = np.linspace(0, 50, 20)
    rates = np.linspace(0.02, 0.06, n_samples)
    evaluator = SurvivalEvaluator(
        np.exp(-rates[:, None] * grid),
        grid,
        np.linspace(1, 49, n_samples),
        np.ones(n_samples),
    )
    probabilities = evaluator.predict_multi_probabilities_from_curve(
        evaluator.event_times
    )
    expected = km_calibration(
        probabilities.mean(axis=0),
        evaluator.event_times,
        evaluator.event_times,
        evaluator.event_indicators,
    )

    tracemalloc.start()
    try:
        score = evaluator.km_calibration(batch_size=batch_size)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert score == pytest.approx(expected)
    assert peak < probabilities.nbytes


def test_log_rank_and_auprc(evaluator_data):
    evaluator = evaluator_data["evaluator"]

    p_value, statistic = evaluator.log_rank()
    assert np.isfinite(p_value)
    assert np.isfinite(statistic)

    auprc_value = evaluator.auprc(n_quad=64)
    assert 0.0 <= auprc_value <= 1.0


def test_time_coordinates_setter_refreshes_dimension_metadata(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    per_sample_grid = np.tile(evaluator.time_coordinates, (evaluator_data["n_test"], 1))

    evaluator.time_coordinates = per_sample_grid

    assert evaluator.ndim_time == 2
    assert evaluator.predict_probability_from_curve(8.0).shape == (
        evaluator_data["n_test"],
    )


def test_pred_survs_setter_rejects_prediction_row_count_mismatch(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    bad_curves = np.ones(
        (evaluator_data["n_test"] + 1, evaluator.time_coordinates.shape[-1])
    )

    with pytest.raises(ValueError, match="prediction rows"):
        evaluator.pred_survs = bad_curves


def test_pred_survs_setter_accepts_raw_curves_after_zero_padding():
    evaluator = SurvivalEvaluator(
        pred_survs=np.array([[0.8, 0.6, 0.4], [0.9, 0.7, 0.5]]),
        time_coordinates=np.array([1.0, 2.0, 3.0]),
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 0]),
    )

    evaluator.pred_survs = np.array([[0.7, 0.5, 0.2], [0.8, 0.6, 0.3]])

    assert evaluator.pred_survs.shape == (2, 4)
    np.testing.assert_allclose(evaluator.pred_survs[:, 0], [1.0, 1.0])
    np.testing.assert_allclose(evaluator.time_coordinates, [0.0, 1.0, 2.0, 3.0])


def test_prediction_setters_preserve_float32_when_padding():
    evaluator = SurvivalEvaluator(
        pred_survs=np.array([[0.8, 0.6], [0.9, 0.7]], dtype=np.float32),
        time_coordinates=np.array([1.0, 2.0], dtype=np.float32),
        event_times=np.array([1.0, 2.0], dtype=np.float32),
        event_indicators=np.array([True, False]),
    )

    evaluator.pred_survs = np.array([[0.7, 0.4], [0.8, 0.5]], dtype=np.float32)
    evaluator.time_coordinates = np.array([2.0, 4.0], dtype=np.float32)

    assert evaluator.pred_survs.dtype == np.float32
    assert evaluator.time_coordinates.dtype == np.float32


def test_time_coordinates_setter_accepts_raw_grid_after_zero_padding():
    evaluator = SurvivalEvaluator(
        pred_survs=np.array([[0.8, 0.6, 0.4], [0.9, 0.7, 0.5]]),
        time_coordinates=np.array([1.0, 2.0, 3.0]),
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 0]),
    )

    evaluator.time_coordinates = np.array([2.0, 4.0, 6.0])

    assert evaluator.time_coordinates.shape == (4,)
    np.testing.assert_allclose(evaluator.time_coordinates, [0.0, 2.0, 4.0, 6.0])
    np.testing.assert_allclose(evaluator.pred_survs[:, 0], [1.0, 1.0])


def test_time_coordinates_setter_pads_tiny_positive_start():
    evaluator = SurvivalEvaluator(
        pred_survs=np.array([[0.8, 0.6, 0.4], [0.9, 0.7, 0.5]]),
        time_coordinates=np.array([1.0, 2.0, 3.0]),
        event_times=np.array([1.0, 2.0]),
        event_indicators=np.array([1, 0]),
    )
    evaluator.time_coordinates = np.array([1e-12, 2.0, 3.0])
    np.testing.assert_array_equal(evaluator.time_coordinates, [0.0, 1e-12, 2.0, 3.0])
    assert evaluator.pred_survs.shape[-1] == evaluator.time_coordinates.size


def test_set_prediction_inputs_updates_curves_and_times_together(evaluator_data):
    evaluator = evaluator_data["evaluator"]
    original_times = evaluator.predicted_event_times.copy()
    new_time_grid = np.array([0.0, 1.0, 3.0, 7.0])
    new_curves = np.exp(
        -0.25 * np.outer(np.ones(evaluator_data["n_test"]), new_time_grid)
    )

    evaluator.set_prediction_inputs(
        pred_survs=new_curves, time_coordinates=new_time_grid
    )

    assert evaluator.ndim_surv == 2
    assert evaluator.ndim_time == 1
    np.testing.assert_allclose(evaluator.time_coordinates, new_time_grid)
    assert evaluator.pred_survs.shape == (evaluator_data["n_test"], new_time_grid.size)
    assert not np.allclose(evaluator.predicted_event_times, original_times)


@pytest.mark.parametrize("evaluator_class", [SurvivalEvaluator, IntervalCenEvaluator])
def test_interpolation_updates_invalidate_cached_event_times(evaluator_class):
    predictions = np.array([[1, 0.9, 0.2], [1, 0.6, 0.1]])
    times = np.array([0, 2, 4])
    if evaluator_class is SurvivalEvaluator:
        outcomes = {"event_times": [1, 3], "event_indicators": [1, 0]}
    else:
        outcomes = {"left_limits": [1, 2], "right_limits": [2, 3]}
    evaluator = evaluator_class(predictions, times, **outcomes)
    previous = evaluator.predicted_event_times
    evaluator.interpolation = "pChIp"
    expected = evaluator_class(predictions, times, interpolation="Pchip", **outcomes)
    np.testing.assert_allclose(
        evaluator.predicted_event_times, expected.predicted_event_times
    )
    assert not np.allclose(evaluator.predicted_event_times, previous)

    refreshed = evaluator.predicted_event_times
    with pytest.raises(ValueError, match="interpolation"):
        evaluator.interpolation = "cubic"
    assert evaluator.predicted_event_times is refreshed


@pytest.mark.parametrize("evaluator_class", [SurvivalEvaluator, IntervalCenEvaluator])
def test_invalid_curve_updates_preserve_cached_event_times(evaluator_class):
    predictions = np.array([[1, 0.9, 0.2], [1, 0.6, 0.1]])
    times = np.array([0, 2, 4])
    if evaluator_class is SurvivalEvaluator:
        outcomes = {"event_times": [1, 3], "event_indicators": [1, 0]}
    else:
        outcomes = {"left_limits": [1, 2], "right_limits": [2, 3]}
    evaluator = evaluator_class(predictions, times, **outcomes)
    previous = evaluator.predicted_event_times
    with pytest.raises(ValueError, match="nonincreasing"):
        evaluator.pred_survs = [[1, 0.9, 0.95], [1, 0.6, 0.1]]
    np.testing.assert_equal(evaluator.pred_survs, predictions)
    assert evaluator.predicted_event_times is previous


@pytest.mark.parametrize("evaluator_class", [SurvivalEvaluator, IntervalCenEvaluator])
@pytest.mark.parametrize("setting", ["pred_survs", "time_coordinates"])
def test_prediction_updates_refresh_cached_event_times(evaluator_class, setting):
    predictions = np.array([[1, 0.9, 0.2], [1, 0.6, 0.1]])
    times = np.array([0, 2, 4])
    if evaluator_class is SurvivalEvaluator:
        outcomes = {"event_times": [1, 3], "event_indicators": [1, 0]}
    else:
        outcomes = {"left_limits": [1, 2], "right_limits": [2, 3]}
    evaluator = evaluator_class(predictions, times, **outcomes)
    previous = evaluator.predicted_event_times
    if setting == "pred_survs":
        evaluator.pred_survs = predictions**2
        expected = evaluator_class(predictions**2, times, **outcomes)
    else:
        evaluator.time_coordinates = times * 2
        expected = evaluator_class(predictions, times * 2, **outcomes)
    np.testing.assert_allclose(
        evaluator.predicted_event_times, expected.predicted_event_times
    )
    assert not np.allclose(evaluator.predicted_event_times, previous)
