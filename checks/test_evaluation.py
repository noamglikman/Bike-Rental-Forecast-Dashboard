
import pytest

from evaluation import calculate_mae, calculate_rmse


def test_mae_assignment_example():
    assert calculate_mae(
        [10, 20, 30], [12, 17, 31]
    ) == pytest.approx(2)


def test_rmse_assignment_example():
    assert calculate_rmse(
        [10, 20, 30], [12, 17, 31]
    ) == pytest.approx((14 / 3) ** 0.5)


@pytest.mark.parametrize("metric", [calculate_mae, calculate_rmse])
def test_perfect_prediction(metric):
    assert metric([0, 10, 20], [0, 10, 20]) == 0


@pytest.mark.parametrize("metric", [calculate_mae, calculate_rmse])
def test_fractional_predictions(metric):
    assert metric(
        [1, 2], [1.5, 2.5]
    ) == pytest.approx(0.5)


@pytest.mark.parametrize("metric", [calculate_mae, calculate_rmse])
@pytest.mark.parametrize("actual,predicted", [
    ([], []),
    ([1, 2], [1]),
    ([[1]], [[1]]),
    ([float("nan")], [1]),
    ([1], [float("inf")]),
])
def test_invalid_inputs(metric, actual, predicted):
    with pytest.raises(ValueError):
        metric(actual, predicted)

from evaluation import calculate_coverage, calculate_mean_width


def test_interval_coverage():
    actual = [10, 20, 25]
    lower = [8, 18, 28]
    upper = [12, 25, 35]

    assert calculate_coverage(
        actual, lower, upper
    ) == pytest.approx(2 / 3)


def test_interval_mean_width():
    lower = [8, 18, 28]
    upper = [12, 25, 35]

    assert calculate_mean_width(
        lower, upper
    ) == pytest.approx(6)


def test_interval_inclusive_endpoints():
    assert calculate_coverage(
        [5, 15], [5, 10], [10, 15]
    ) == 1.0


def test_interval_negative_endpoint():
    assert calculate_coverage(
        [0], [-5], [5]
    ) == 1.0

    assert calculate_mean_width(
        [-5], [5]
    ) == 10.0


def test_interval_no_coverage():
    assert calculate_coverage(
        [20], [5], [10]
    ) == 0.0


def test_interval_invalid_bounds():
    with pytest.raises(ValueError):
        calculate_coverage([5], [10], [2])

    with pytest.raises(ValueError):
        calculate_mean_width([10], [2])


def test_interval_empty_inputs():
    with pytest.raises(ValueError):
        calculate_coverage([], [], [])

    with pytest.raises(ValueError):
        calculate_mean_width([], [])


def test_interval_mismatched_lengths():
    with pytest.raises(ValueError):
        calculate_coverage([1, 2], [0], [3])


def test_interval_nonfinite_values():
    with pytest.raises(ValueError):
        calculate_mean_width([0], [float("inf")])
