import numpy as np
import pandas as pd
import pytest
import torch

from SurvivalEVAL.evaluations.others import (
    auprc_ic,
    auprc_right_censored_grid,
    auprc_uncensored_grid,
)
from SurvivalEVAL.evaluations.util import (
    align_curve_and_time_coordinates,
    check_and_convert,
    check_and_convert_event_data,
    check_and_convert_event_indicators,
    check_and_convert_probabilities,
    check_monotonicity,
    make_monotonic,
    predict_median_st,
    predict_prob_from_curve,
    predict_rmst,
    survival_to_quantile,
    validate_time_point,
    validate_time_points,
    zero_padding,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_check_and_convert_reuses_supported_float_arrays(dtype):
    values = np.array([1.0, 2.0, 3.0], dtype=dtype)

    converted = check_and_convert(values)

    assert converted is values
    assert converted.dtype == dtype


def test_check_and_convert_preserves_read_only_noncontiguous_arrays():
    values = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    values.flags.writeable = False

    converted = check_and_convert(values)

    assert converted is values
    assert not converted.flags.c_contiguous
    assert not converted.flags.writeable


def test_check_and_convert_preserves_memmap(tmp_path):
    values = np.memmap(tmp_path / "values.dat", dtype=np.float32, mode="w+", shape=(3,))
    values[:] = [1.0, 2.0, 3.0]

    converted = check_and_convert(values)

    assert converted is values
    assert isinstance(converted, np.memmap)


def test_check_and_convert_promotes_integer_inputs_to_float64():
    converted = check_and_convert([1, 2, 3])

    assert converted.dtype == np.float64
    np.testing.assert_array_equal(converted, [1.0, 2.0, 3.0])


def test_check_and_convert_copies_only_when_requested():
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    converted = check_and_convert(values, copy=True)

    assert converted.dtype == values.dtype
    assert not np.shares_memory(converted, values)


def test_check_and_convert_reuses_pandas_float_storage():
    values = pd.Series([1.0, 2.0, 3.0], dtype="float32")
    pandas_array = values.to_numpy(copy=False)

    converted = check_and_convert(values)

    assert converted.dtype == np.float32
    assert np.shares_memory(converted, pandas_array)


def test_check_and_convert_promotes_object_backed_numeric_pandas_data():
    values = pd.DataFrame(
        {
            "count": pd.Series([1, 2], dtype="Int64"),
            "weight": pd.Series([1.5, 2.5], dtype="Float32"),
        }
    )
    assert values.to_numpy(copy=False).dtype == object

    converted = check_and_convert(values)

    assert converted.dtype == np.float64
    np.testing.assert_allclose(converted, [[1.0, 1.5], [2.0, 2.5]])


def test_check_and_convert_rejects_missing_nullable_pandas_data():
    values = pd.Series([True, pd.NA], dtype="boolean")

    with pytest.raises(ValueError, match="contains null values"):
        check_and_convert(values)


def test_check_and_convert_rejects_nonnumeric_pandas_extensions():
    values = pd.Series(["1", "2"], dtype="string")

    with pytest.raises(TypeError, match="must contain real numeric values"):
        check_and_convert(values)


def test_check_and_convert_reuses_cpu_torch_storage():
    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)

    converted = check_and_convert(values)

    assert converted.dtype == np.float32
    assert np.shares_memory(converted, values.detach().numpy())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(8,), (2, 4), (2, 2, 2)])
@pytest.mark.parametrize("copy", [False, True])
def test_probability_validation_preserves_shape_and_storage(
    dtype: type,
    shape: tuple[int, ...],
    copy: bool,
) -> None:
    values = np.linspace(0, 1, 16, dtype=dtype)[::2].reshape(shape)
    values.flags.writeable = False
    converted = check_and_convert_probabilities(values, copy=copy)
    np.testing.assert_array_equal(converted, values)
    assert converted.dtype == dtype
    assert np.shares_memory(converted, values) == (not copy)
    assert not values.flags.writeable


@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf, -np.inf, np.nan])
def test_probability_validation_rejects_invalid_values(value: float) -> None:
    with pytest.raises(ValueError, match="predictions"):
        check_and_convert_probabilities([0, value, 1], input_name="predictions")


@pytest.mark.parametrize("competing_risks", [False, True])
@pytest.mark.parametrize("copy", [False, True])
def test_event_indicator_validation_without_times(
    competing_risks: bool,
    copy: bool,
) -> None:
    values = np.array([0, 1, 2] if competing_risks else [0, 1, 1], dtype=np.int64)
    values.flags.writeable = False
    converted = check_and_convert_event_indicators(
        values, competing_risks=competing_risks, copy=copy
    )
    np.testing.assert_array_equal(converted, values)
    assert converted.dtype == (values.dtype if competing_risks else bool)
    assert np.shares_memory(converted, values) == (competing_risks and not copy)
    assert not values.flags.writeable


@pytest.mark.parametrize("competing_risks", [False, True])
@pytest.mark.parametrize(
    "labels", [[-1, 0], [0, 0.5], [0, np.inf], [0, np.nan], [[0, 1]]]
)
def test_event_indicator_validation_rejects_invalid_labels(
    labels: list,
    competing_risks: bool,
) -> None:
    with pytest.raises(ValueError):
        check_and_convert_event_indicators(labels, competing_risks=competing_risks)


def test_check_and_convert_event_data_preserves_compatible_arrays():
    event_times = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    event_indicators = np.array([True, False, True])

    converted_times, converted_indicators = check_and_convert_event_data(
        event_times, event_indicators
    )

    assert converted_times is event_times
    assert converted_indicators is event_indicators


def test_check_and_convert_event_data_validates_binary_indicators():
    event_times = np.array([1.0, 2.0, 3.0])

    _, converted = check_and_convert_event_data(event_times, [1, 0, 1])

    assert converted.dtype == bool
    np.testing.assert_array_equal(converted, [True, False, True])

    with pytest.raises(ValueError, match="only 0 and 1"):
        check_and_convert_event_data(event_times, [1, 2, 0])


def test_check_and_convert_event_data_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        check_and_convert_event_data([1.0, 2.0], [1])


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.bool_])
@pytest.mark.parametrize("copy", [False, True])
def test_check_and_convert_event_data_preserves_cause_labels(dtype, copy):
    times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    labels = np.array([0, 1, 2] if dtype != np.bool_ else [0, 1, 1], dtype=dtype)
    times.flags.writeable = labels.flags.writeable = False
    converted_times, converted_labels = check_and_convert_event_data(
        times, labels, competing_risks=True, copy=copy
    )
    np.testing.assert_array_equal(converted_times, times)
    np.testing.assert_array_equal(converted_labels, labels)
    assert converted_labels.dtype == labels.dtype
    assert np.shares_memory(converted_times, times) == (not copy)
    assert np.shares_memory(converted_labels, labels) == (not copy)


@pytest.mark.parametrize("labels", [[0, -1], [0, 1.5], [0, np.inf], [0, np.nan]])
def test_check_and_convert_event_data_rejects_invalid_causes(labels):
    with pytest.raises(ValueError):
        check_and_convert_event_data([0, 1], labels, competing_risks=True)


@pytest.mark.parametrize("interpolation", ["None", "Linear"])
def test_predict_rmst_accumulates_float32_inputs_in_float64(interpolation):
    curves = np.array([[1.0, 0.8, 0.5], [1.0, 0.6, 0.2]], dtype=np.float32)
    times = np.array([0.0, 1.0, 3.0], dtype=np.float32)

    result = predict_rmst(curves, times, interpolation)
    expected = predict_rmst(
        curves.astype(np.float64), times.astype(np.float64), interpolation
    )

    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected)


def test_predict_median_st_pchip_with_close_float32_times() -> None:
    """The inverse PCHIP grid needs distinct points even on a narrow interval."""
    times = np.array([0, 65536, 65537, 65538], dtype=np.float32)
    curve = np.array([1, 1, 0, 0], dtype=np.float32)

    # Flat neighboring segments make the crossing symmetric about the midpoint.
    median = predict_median_st(curve, times, interpolation="Pchip")
    assert median == pytest.approx(65536.5, abs=1e-8)


@pytest.mark.parametrize(
    ("curves", "time_coordinates", "expected_curves", "expected_times"),
    [
        (
            np.array([1.0, 0.5, 0.0]),
            np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]]),
            np.array([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]]),
            np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]]),
        ),
        (
            np.array([[1.0, 0.7, 0.2], [1.0, 0.4, 0.1]]),
            np.array([0.0, 1.0, 2.0]),
            np.array([[1.0, 0.7, 0.2], [1.0, 0.4, 0.1]]),
            np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]),
        ),
    ],
)
def test_align_curve_and_time_coordinates_broadcasts_shared_inputs(
    curves,
    time_coordinates,
    expected_curves,
    expected_times,
):
    aligned_curves, aligned_times = align_curve_and_time_coordinates(
        curves, time_coordinates
    )

    np.testing.assert_allclose(aligned_curves, expected_curves)
    np.testing.assert_allclose(aligned_times, expected_times)


@pytest.mark.parametrize(
    "times, indicators, message",
    [
        ([[1.0, 2.0]], [[1, 0]], "1D"),
        ([-1.0, 2.0], [1, 0], "non-negative"),
        ([1.0, np.inf], [1, 0], "finite"),
        ([1.0, -np.inf], [1, 0], "finite"),
        ([1.0, np.nan], [1, 0], "null values"),
    ],
)
def test_check_and_convert_event_data_validates_observed_times(
    times,
    indicators,
    message,
):
    with pytest.raises(ValueError, match=message):
        check_and_convert_event_data(times, indicators)


def test_check_and_convert_event_data_copies_readonly_outcomes():
    times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    indicators = np.array([True, False, True])
    times.flags.writeable = False
    indicators.flags.writeable = False
    converted_times, converted_indicators = check_and_convert_event_data(
        times, indicators, copy=True
    )
    np.testing.assert_array_equal(converted_times, times)
    np.testing.assert_array_equal(converted_indicators, indicators)
    assert not np.shares_memory(converted_times, times)
    assert not np.shares_memory(converted_indicators, indicators)
    assert not times.flags.writeable
    assert not indicators.flags.writeable


def test_align_curve_and_time_coordinates_accepts_external_sample_count():
    curves, times = align_curve_and_time_coordinates(
        curves=np.array([1.0, 0.5, 0.0]),
        time_coordinates=np.array([0.0, 1.0, 2.0]),
        n_samples=2,
    )

    assert curves.shape == times.shape == (2, 3)


def test_zero_padding_supports_1d_curve_and_1d_time_coordinates():
    curve = np.array([0.8, 0.5, 0.1], dtype=np.float32)
    time_coordinates = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    padded_curve, padded_times = zero_padding(curve, time_coordinates)

    np.testing.assert_allclose(padded_curve, [1.0, 0.8, 0.5, 0.1])
    np.testing.assert_allclose(padded_times, [0.0, 1.0, 2.0, 3.0])
    assert isinstance(padded_curve, np.ndarray)
    assert isinstance(padded_times, np.ndarray)
    assert padded_curve.ndim == 1
    assert padded_curve.dtype == curve.dtype
    assert padded_times.dtype == time_coordinates.dtype


@pytest.mark.parametrize(
    ("pred_curves", "time_coordinates", "message"),
    [
        ([0.8, 0.5, 0.1], np.array([1.0, 2.0, 3.0]), "pred_curves"),
        (np.array([0.8, 0.5, 0.1]), [1.0, 2.0, 3.0], "time_coordinates"),
        (
            np.array(["0.8", "0.5", "0.1"]),
            np.array([1.0, 2.0, 3.0]),
            "pred_curves",
        ),
        (
            np.array([0.8, 0.5, 0.1]),
            np.array(["1.0", "2.0", "3.0"]),
            "time_coordinates",
        ),
    ],
)
def test_zero_padding_rejects_invalid_input_datatypes(
    pred_curves,
    time_coordinates,
    message,
):
    with pytest.raises(TypeError, match=message):
        zero_padding(pred_curves, time_coordinates)


def test_zero_padding_rejects_empty_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        zero_padding(np.array([]), np.array([]))


def test_zero_padding_rejects_negative_time_coordinates():
    with pytest.raises(ValueError, match="non-negative"):
        zero_padding(np.array([1.0, 0.8, 0.5]), np.array([-1.0, 1.0, 2.0]))


def test_zero_padding_preserves_1d_curve_that_already_starts_at_zero():
    curve = np.array([0.8, 0.5, 0.1])
    time_coordinates = np.array([0.0, 2.0, 3.0])

    padded_curve, padded_times = zero_padding(curve, time_coordinates)

    assert padded_curve is curve
    assert padded_times is time_coordinates


@pytest.mark.parametrize(
    "curves",
    [
        np.array([1.0, 0.6, 0.2]),
        np.array([[1.0, 0.6, 0.2], [1.0, 0.5, 0.1]]),
    ],
)
def test_zero_padding_uses_2d_time_coordinates(curves):
    time_coordinates = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]])

    padded_curves, padded_times = zero_padding(curves, time_coordinates)

    np.testing.assert_allclose(padded_times[:, 0], 0.0)
    np.testing.assert_allclose(padded_times[:, 1:], time_coordinates)
    if curves.ndim == 1:
        np.testing.assert_allclose(padded_curves[0], 1.0)
        np.testing.assert_allclose(padded_curves[1:], curves)
    else:
        np.testing.assert_allclose(padded_curves[:, 0], 1.0)
        np.testing.assert_allclose(padded_curves[:, 1:], curves)


def test_zero_padding_does_not_duplicate_existing_2d_zero_coordinates():
    curves = np.array([[0.9, 0.5, 0.1], [0.8, 0.4, 0.1]])
    time_coordinates = np.array([[0.0, 1.0, 2.0], [0.0, 1.5, 3.0]])

    padded_curves, padded_times = zero_padding(curves, time_coordinates)

    np.testing.assert_allclose(padded_curves, curves)
    np.testing.assert_allclose(padded_times, time_coordinates)
    assert np.all(np.diff(padded_times, axis=1) > 0)


def test_zero_padding_rejects_mixed_2d_grid_starts():
    with pytest.raises(ValueError, match="All rows"):
        zero_padding(
            np.array([[1.0, 0.5, 0.1], [1.0, 0.4, 0.1]]),
            np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]),
        )


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 2, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("shared_grid", [True, False])
@pytest.mark.parametrize("initial_value", [0.0, 1.0])
def test_zero_padding_preserves_ranks_dtypes_and_readonly_inputs(
    shape,
    dtype,
    shared_grid,
    initial_value,
):
    # Noncontiguous inputs must also remain unchanged.
    curves = np.arange(np.prod(shape) * 2, dtype=dtype).reshape(*shape[:-1], 6)[
        ..., ::2
    ]
    times = np.array([1, 2, 3], dtype=dtype)
    if not shared_grid:
        times = np.stack((times, times * 2))
    original_curves, original_times = curves.copy(), times.copy()
    curves.flags.writeable = False
    times.flags.writeable = False

    padded_curves, padded_times = zero_padding(
        pred_curves=curves, time_coordinates=times, initial_value=initial_value
    )

    assert padded_curves.shape == (*shape[:-1], 4)
    assert padded_times.shape == (*times.shape[:-1], 4)
    assert padded_curves.dtype == curves.dtype
    assert padded_times.dtype == times.dtype
    np.testing.assert_array_equal(padded_curves[..., 0], initial_value)
    np.testing.assert_array_equal(padded_times[..., 0], 0)
    np.testing.assert_array_equal(padded_curves[..., 1:], original_curves)
    np.testing.assert_array_equal(padded_times[..., 1:], original_times)
    np.testing.assert_array_equal(curves, original_curves)
    np.testing.assert_array_equal(times, original_times)


def test_zero_padding_returns_original_cifs_on_existing_zero_grid():
    cifs = np.zeros((2, 3, 4), dtype=np.float32)
    times = np.array([0, 1, 2, 3], dtype=np.float32)
    padded_cifs, padded_times = zero_padding(cifs, times, initial_value=0.0)
    assert padded_cifs is cifs
    assert padded_times is times


def test_zero_padding_supports_fractional_initial_probability():
    curves, times = zero_padding(
        np.array([0.2, 0.1]), np.array([1, 2]), initial_value=0.5
    )
    np.testing.assert_equal(curves, [0.5, 0.2, 0.1])
    np.testing.assert_equal(times, [0, 1, 2])


@pytest.mark.parametrize("first_time", [1e-12, np.nextafter(0.0, 1.0)])
def test_zero_padding_includes_exact_zero_for_tiny_positive_starts(first_time):
    curves, times = zero_padding(
        np.array([0.1, 0.2]), np.array([first_time, 1.0]), initial_value=0.0
    )
    np.testing.assert_equal(times, [0.0, first_time, 1.0])
    np.testing.assert_equal(curves, [0.0, 0.1, 0.2])


@pytest.mark.parametrize("time", [np.nan, np.inf, -np.inf])
def test_zero_padding_rejects_nonfinite_times(time):
    with pytest.raises(ValueError, match="finite"):
        zero_padding(np.array([0.8, 0.5]), np.array([0, time]))


@pytest.mark.parametrize("initial_value", [-1, 2, np.nan, np.inf])
def test_zero_padding_rejects_invalid_initial_probabilities(initial_value):
    with pytest.raises(ValueError, match="initial_value"):
        zero_padding(
            np.array([0.8, 0.5]), np.array([1, 2]), initial_value=initial_value
        )


@pytest.mark.parametrize("initial_value", ["0", [0], 1j])
def test_zero_padding_rejects_nonnumeric_initial_probabilities(initial_value):
    with pytest.raises(TypeError, match="initial_value"):
        zero_padding(
            np.array([0.8, 0.5]), np.array([1, 2]), initial_value=initial_value
        )


def test_zero_padding_rejects_fractional_initial_value_for_integer_curves():
    with pytest.raises(ValueError, match="integral"):
        zero_padding(np.array([1, 0]), np.array([1, 2]), initial_value=0.5)


@pytest.mark.parametrize(
    "curves, times, error, match",
    [
        (np.array(1), np.array([1]), TypeError, "1D, 2D or 3D"),
        (np.zeros((1, 1, 1, 2)), np.array([1, 2]), TypeError, "1D, 2D or 3D"),
        (np.zeros(2), np.array(1), TypeError, "1D or 2D"),
        (np.zeros(2), np.ones((1, 1, 2)), TypeError, "1D or 2D"),
        (np.ones(3), np.array([1, 2]), ValueError, "same number of time points"),
        (np.ones((0, 2)), np.array([1, 2]), ValueError, "non-empty"),
        (np.ones((2, 0, 2)), np.array([1, 2]), ValueError, "non-empty"),
        (np.ones(2), np.zeros((0, 2)), ValueError, "non-empty"),
        (np.array([1j, 0j]), np.array([1, 2]), TypeError, "real numeric"),
        (np.ones(2), np.array([1j, 2j]), TypeError, "real numeric"),
        (np.ones((2, 2)), np.array([[0, 1], [1e-12, 1]]), ValueError, "All rows"),
    ],
)
def test_zero_padding_rejects_invalid_shapes_and_complex_arrays(
    curves,
    times,
    error,
    match,
):
    with pytest.raises(error, match=match):
        zero_padding(curves, times)


@pytest.mark.parametrize(
    ("values", "direction", "expected"),
    [
        ([1.0, 2.0, 2.0], "increasing", True),
        ([1.0, 2.0, 2.0], "decreasing", False),
        ([2.0, 2.0, 1.0], "increasing", False),
        ([2.0, 2.0, 1.0], "decreasing", True),
    ],
)
def test_check_monotonicity_respects_direction(values, direction, expected):
    assert check_monotonicity(values, direction=direction) is expected


def test_check_monotonicity_checks_each_row_and_preserves_legacy_default():
    increasing = np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 2.0]])

    assert check_monotonicity(increasing)
    assert check_monotonicity(increasing, direction="increasing")
    assert not check_monotonicity(increasing, direction="decreasing")


def test_check_monotonicity_handles_repeated_infinities():
    increasing = np.array([[0.0, np.inf, np.inf], [1.0, 2.0, np.inf]])
    decreasing = np.array([[np.inf, np.inf, 2.0], [np.inf, 1.0, 1.0]])

    assert check_monotonicity(increasing, direction="increasing")
    assert check_monotonicity(decreasing, direction="decreasing")
    assert not check_monotonicity(increasing, direction="decreasing")


def test_check_monotonicity_rejects_unknown_direction():
    with pytest.raises(ValueError, match="direction"):
        check_monotonicity([0.0, 1.0], direction="sideways")


def test_make_monotonic_corrects_increasing_survival_curve():
    survival_curves = np.array([[0.2, 0.5, 0.8]])

    result = make_monotonic(survival_curves, np.array([0.0, 1.0, 2.0]), method="floor")

    assert check_monotonicity(result, direction="decreasing")
    np.testing.assert_allclose(result, [[0.2, 0.2, 0.2]])


def test_make_monotonic_isotonic_is_l2_optimal_for_increasing_curve():
    result = make_monotonic(
        np.array([0.45, 0.13, 0.40]),
        np.array([0.0, 1.0, 2.0]),
        method="isotonic",
        direction="increasing",
    )

    assert result.ndim == 1
    np.testing.assert_allclose(result, [0.29, 0.29, 0.40])


def test_make_monotonic_isotonic_supports_2d_decreasing_curves():
    curves = np.array(
        [
            [0.60, 0.20, 0.40],
            [0.90, 0.50, 0.10],
        ]
    )

    result = make_monotonic(
        curves,
        np.array([0.0, 1.0, 2.0]),
        method="isotonic",
    )

    assert result.shape == curves.shape
    np.testing.assert_allclose(
        result,
        [
            [0.60, 0.30, 0.30],
            [0.90, 0.50, 0.10],
        ],
    )


def test_make_monotonic_ceil_preserves_legacy_default_behavior():
    result = make_monotonic(
        np.array([[0.90, 0.70, 0.80]]),
        np.array([0.0, 1.0, 2.0]),
    )

    np.testing.assert_allclose(result, [[0.90, 0.80, 0.80]])


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("ceil", [0.10, 0.50, 0.50]),
        ("floor", [0.10, 0.30, 0.30]),
    ],
)
def test_make_monotonic_accumulators_support_increasing_curves(method, expected):
    result = make_monotonic(
        np.array([0.10, 0.50, 0.30]),
        np.array([0.0, 1.0, 2.0]),
        method=method,
        direction="increasing",
    )

    np.testing.assert_allclose(result, expected)


def test_make_monotonic_bootstrap_supports_increasing_cdf():
    result = make_monotonic(
        np.array([0.20, 0.60, 0.40]),
        np.array([0.0, 1.0, 2.0]),
        method="bootstrap",
        direction="increasing",
        seed=0,
        num_bs=100,
    )

    assert result.ndim == 1
    assert check_monotonicity(result, direction="increasing")


@pytest.mark.parametrize(
    ("curves", "times", "kwargs", "message"),
    [
        (
            np.array([0.9, 0.5, 0.1]),
            np.array([0.0, 1.0, 2.0]),
            {"method": "unknown"},
            "method",
        ),
        (
            np.array([0.9, 0.5, 0.1]),
            np.array([0.0, 1.0, 2.0]),
            {"direction": "sideways"},
            "direction",
        ),
        (
            np.ones((1, 1, 3)),
            np.array([0.0, 1.0, 2.0]),
            {},
            "1-D or 2-D",
        ),
        (
            np.array([0.9, 0.5, 0.1]),
            np.array([[0.0, 1.0, 2.0]]),
            {},
            "times_coordinate must be a 1-D",
        ),
        (
            np.array([0.9, 0.5, 0.1]),
            np.array([0.0, 1.0]),
            {},
            "same number of time points",
        ),
        (
            np.array([0.9, 0.5, 0.1]),
            np.array([0.0, 2.0, 1.0]),
            {},
            "sorted in ascending order",
        ),
    ],
)
def test_make_monotonic_rejects_invalid_inputs(curves, times, kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_monotonic(curves, times, **kwargs)


@pytest.mark.parametrize("target_time, expected", [(0, 1), (0.5, 0.9), (1, 0.8)])
def test_predict_prob_from_curve_pads_time_grid_starting_after_zero(
    target_time: float,
    expected: float,
) -> None:
    prob = predict_prob_from_curve(
        survival_curve=np.array([0.8, 0.5, 0.2]),
        times_coordinate=np.array([1.0, 2.0, 3.0]),
        target_time=target_time,
    )

    assert prob == pytest.approx(expected)


def test_predict_prob_from_curve_accepts_curve_below_one_at_origin():
    prob = predict_prob_from_curve(
        survival_curve=np.array([0.9, 0.8, 0.5]),
        times_coordinate=np.array([0.0, 1.0, 2.0]),
        target_time=1.0,
    )

    assert prob == pytest.approx(0.8)


def test_predict_prob_from_curve_rejects_negative_target_time():
    with pytest.raises(ValueError, match="non-negative"):
        predict_prob_from_curve(
            survival_curve=np.array([1.0, 0.8, 0.5]),
            times_coordinate=np.array([0.0, 1.0, 2.0]),
            target_time=-0.1,
        )


def test_predict_prob_from_curve_rejects_negative_time_coordinates():
    with pytest.raises(ValueError, match="non-negative"):
        predict_prob_from_curve(
            survival_curve=np.array([1.0, 0.8, 0.5]),
            times_coordinate=np.array([-1.0, 1.0, 2.0]),
            target_time=1.0,
        )


def test_validate_time_point_accepts_scalar():
    result = validate_time_point(1.5, input_name="target_time")

    assert result == 1.5


def test_validate_time_point_rejects_non_numeric_scalar():
    with pytest.raises(TypeError, match="target_time must be a numeric scalar"):
        validate_time_point("1.5", input_name="target_time")


def test_validate_time_point_rejects_array_like_input():
    with pytest.raises(TypeError, match="target_time must be a numeric scalar"):
        validate_time_point([1.5], input_name="target_time")


def test_validate_time_points_rejects_scalar():
    with pytest.raises(ValueError, match="1-D array"):
        validate_time_points(1.5)


def test_validate_time_points_rejects_non_1d_inputs():
    with pytest.raises(ValueError, match="1-D array"):
        validate_time_points(np.array([[1.0, 2.0]]))


def test_validate_time_points_rejects_negative_values():
    with pytest.raises(ValueError, match="non-negative"):
        validate_time_points(np.array([1.0, -0.1]))


def test_validate_time_points_reuses_compatible_numpy_array():
    time_points = np.array([1.0, 2.0, 3.0], dtype=float)

    validated = validate_time_points(time_points)

    assert validated is time_points


@pytest.mark.parametrize(
    "curves, times",
    [
        (np.array([[1, 0.8, 0.5]]), np.array([0, 1, 2])),
        (np.array([1, 0.8, 0.5]), np.array([[0, 1, 2]])),
        (np.array([[1, 0.8, 0.5]]), np.array([[0, 1, 2]])),
    ],
)
def test_predict_prob_from_curve_rejects_non_1d_inputs(
    curves: np.ndarray,
    times: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="must be 1-D arrays"):
        predict_prob_from_curve(curves, times, 1.0)


def test_survival_to_quantile_rejects_increasing_survival_probabilities():
    with pytest.raises(ValueError, match="nonincreasing"):
        survival_to_quantile(
            surv_prob=[[0.2, 0.5, 0.8]],
            time_coordinates=[[0.0, 1.0, 2.0]],
            quantile_levels=[0.25, 0.5],
        )


def test_survival_to_quantile_rejects_decreasing_time_coordinates():
    with pytest.raises(ValueError, match="strictly increasing"):
        survival_to_quantile(
            surv_prob=[[1.0, 0.8, 0.5]],
            time_coordinates=[[2.0, 1.0, 0.0]],
            quantile_levels=[0.25, 0.5],
        )


def test_survival_to_quantile_rejects_duplicate_time_coordinates():
    with pytest.raises(ValueError, match="strictly increasing"):
        survival_to_quantile(
            surv_prob=[[1.0, 0.8, 0.5]],
            time_coordinates=[[0.0, 1.0, 1.0]],
            quantile_levels=[0.25, 0.5],
        )


def test_survival_to_quantile_rejects_decreasing_quantile_levels():
    with pytest.raises(ValueError, match="increasing order"):
        survival_to_quantile(
            surv_prob=[[1.0, 0.8, 0.5]],
            time_coordinates=[[0.0, 1.0, 2.0]],
            quantile_levels=[0.5, 0.25],
        )


def test_survival_to_quantile_handles_all_one_survival_curve_with_pchip():
    result = survival_to_quantile(
        surv_prob=[[1.0, 1.0, 1.0]],
        time_coordinates=[[0.0, 1.0, 2.0]],
        quantile_levels=[0.0, 0.25, 0.5],
    )

    np.testing.assert_allclose(result, [[0.0, np.inf, np.inf]])


@pytest.mark.parametrize("interpolate", ["Linear", "Pchip"])
def test_survival_to_quantile_accepts_grid_starting_after_zero(interpolate):
    result = survival_to_quantile(
        surv_prob=[[0.9, 0.5, 0.2]],
        time_coordinates=[[1.0, 2.0, 3.0]],
        quantile_levels=[0.0, 0.1, 0.5, 0.9],
        interpolate=interpolate,
    )

    # (0, 0) is prepended, the grid points are kept, and the tail is linear.
    np.testing.assert_allclose(result, [[0.0, 1.0, 2.0, 0.9 / (0.8 / 3.0)]])


def test_survival_to_quantile_matches_zero_padded_grid():
    quantile_levels = [0.05, 0.3, 0.6, 0.9]
    result = survival_to_quantile(
        surv_prob=[[0.9, 0.5, 0.2]],
        time_coordinates=[[1.0, 2.0, 3.0]],
        quantile_levels=quantile_levels,
        interpolate="Linear",
    )
    padded = survival_to_quantile(
        surv_prob=[[1.0, 0.9, 0.5, 0.2]],
        time_coordinates=[[0.0, 1.0, 2.0, 3.0]],
        quantile_levels=quantile_levels,
        interpolate="Linear",
    )

    np.testing.assert_allclose(result, padded)


def test_auprc_rejects_decreasing_cdf():
    with pytest.raises(AssertionError, match="non-decreasing"):
        auprc_uncensored_grid(
            pred_cdf=np.array([[0.8, 0.5, 0.2]]),
            time_grid=np.array([0.0, 1.0, 2.0]),
            event_times=np.array([1.0]),
        )


def test_auprc_rejects_decreasing_time_grid():
    with pytest.raises(AssertionError, match="time_grid"):
        auprc_uncensored_grid(
            pred_cdf=np.array([[0.2, 0.5, 0.8]]),
            time_grid=np.array([2.0, 1.0, 0.0]),
            event_times=np.array([1.0]),
        )


def test_auprc_right_censored_rejects_duplicate_time_grid():
    with pytest.raises(AssertionError, match="strictly increasing"):
        auprc_right_censored_grid(
            pred_cdf=np.array([[0.2, 0.5, 0.8]]),
            time_grid=np.array([0.0, 1.0, 1.0]),
            censor_times=np.array([1.0]),
        )


def test_auprc_ic_left_censored_uses_zero_at_origin_by_default():
    pred_cdf = np.array([[0.2, 0.6, 1.0]])
    time_grid = np.array([1.0, 2.0, 3.0])
    left = np.array([0.0])
    right = np.array([np.inf])

    default_score = auprc_ic(pred_cdf, time_grid, left, right)
    overridden_score = auprc_ic(
        pred_cdf,
        time_grid,
        left,
        right,
        left_extrapolation_value=0.2,
    )

    assert default_score == pytest.approx(1.0)
    assert overridden_score == pytest.approx(0.8)
