
import numpy as np


def fit_bayesian(phi, y, alpha, noise_variance):
    """Calculate Bayesian posterior mean and covariance."""
    phi = np.asarray(phi, dtype=float)
    y = np.asarray(y, dtype=float)

    if phi.ndim != 2 or y.ndim != 1:
        raise ValueError("Invalid input dimensions")

    if phi.shape[0] != y.size or phi.size == 0:
        raise ValueError("Invalid training input shapes")

    if not np.isfinite(phi).all() or not np.isfinite(y).all():
        raise ValueError("Training inputs must be finite")

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Alpha must be positive and finite")

    if not np.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Noise variance must be positive and finite")

    d = phi.shape[1]
    identity = np.eye(d)

    precision = (
        alpha * identity
        + (phi.T @ phi) / noise_variance
    )

    rhs = (phi.T @ y) / noise_variance

    posterior_mean = np.linalg.solve(precision, rhs)
    posterior_covariance = np.linalg.solve(
        precision, identity
    )

    return posterior_mean, posterior_covariance


def predict_bayesian(phi, mean, covariance, noise_variance):
    """Calculate predictive mean and variance components."""
    phi = np.asarray(phi, dtype=float)
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)

    if phi.ndim != 1 or mean.ndim != 1:
        raise ValueError("Invalid vector dimensions")

    if phi.size == 0 or phi.shape != mean.shape:
        raise ValueError("Input and mean dimensions must match")

    if covariance.shape != (phi.size, phi.size):
        raise ValueError("Invalid covariance dimensions")

    if not all(
        np.isfinite(value).all()
        for value in (phi, mean, covariance)
    ):
        raise ValueError("Prediction inputs must be finite")

    if not np.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Noise variance must be positive and finite")

    raw_mean = float(phi @ mean)

    coefficient_variance = float(
        phi @ covariance @ phi
    )

    if coefficient_variance < -1e-10:
        raise ValueError("Negative coefficient variance")

    coefficient_variance = max(0.0, coefficient_variance)

    predictive_variance = (
        noise_variance + coefficient_variance
    )

    return {
        "raw_mean": raw_mean,
        "prediction": max(0.0, raw_mean),
        "noise_variance": float(noise_variance),
        "coefficient_variance": coefficient_variance,
        "predictive_variance": predictive_variance,
    }
