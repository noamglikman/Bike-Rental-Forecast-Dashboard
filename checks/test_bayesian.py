
import numpy as np
import pytest

from models.bayesian import fit_bayesian, predict_bayesian


def assignment_example():
    phi = np.array([
        [1, 0],
        [1, 1],
    ])

    y = np.array([2, 4])

    return fit_bayesian(
        phi, y, alpha=1, noise_variance=1
    )


def test_posterior_mean():
    mean, covariance = assignment_example()

    np.testing.assert_allclose(mean, [1.6, 1.2])


def test_posterior_covariance():
    mean, covariance = assignment_example()

    expected = [
        [0.4, -0.2],
        [-0.2, 0.6],
    ]

    np.testing.assert_allclose(covariance, expected)


def test_covariance_symmetry():
    mean, covariance = assignment_example()

    np.testing.assert_allclose(
        covariance, covariance.T, atol=1e-10
    )


def test_predictive_mean():
    mean, covariance = assignment_example()

    result = predict_bayesian(
        [1, 2], mean, covariance, noise_variance=1
    )

    assert result["raw_mean"] == pytest.approx(4)
    assert result["prediction"] == pytest.approx(4)


def test_predictive_variances():
    mean, covariance = assignment_example()

    result = predict_bayesian(
        [1, 2], mean, covariance, noise_variance=1
    )

    assert result["noise_variance"] == pytest.approx(1)
    assert result["coefficient_variance"] == pytest.approx(2)
    assert result["predictive_variance"] == pytest.approx(3)


def test_negative_prediction_clipping():
    result = predict_bayesian(
        [1], [-5], [[1]], noise_variance=1
    )

    assert result["raw_mean"] == -5
    assert result["prediction"] == 0
    assert result["predictive_variance"] == 2


def test_nonnegative_predictive_variance():
    mean, covariance = assignment_example()

    for x in [-10, 0, 10]:
        result = predict_bayesian(
            [1, x], mean, covariance, noise_variance=1
        )

        assert result["coefficient_variance"] >= 0
        assert result["predictive_variance"] >= 1


@pytest.mark.parametrize("alpha", [0, -1, float("nan")])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        fit_bayesian([[1]], [2], alpha, 1)


@pytest.mark.parametrize("noise", [0, -1, float("inf")])
def test_invalid_noise_variance(noise):
    with pytest.raises(ValueError):
        fit_bayesian([[1]], [2], 1, noise)


def test_invalid_training_dimensions():
    with pytest.raises(ValueError):
        fit_bayesian([[1], [2]], [1], 1, 1)


def test_invalid_prediction_dimensions():
    with pytest.raises(ValueError):
        predict_bayesian([1, 2], [1], [[1]], 1)
