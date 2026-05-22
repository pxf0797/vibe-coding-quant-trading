"""Tests for residual computation and EMA smoothing."""
import numpy as np
from src.math.residual import compute_residual, ema_smooth, normalized_residual


def test_compute_residual():
    """Residual = actual - predicted."""
    actual = np.array([100.0, 101.0])
    predicted = np.array([99.0, 100.0])
    res = compute_residual(actual, predicted)
    assert np.allclose(res, [1.0, 1.0])


def test_ema_smooth_damping():
    """EMA of constant values should equal that constant."""
    series = [0.05] * 100
    result = ema_smooth(series, halflife=15.0)
    assert abs(result - 0.05) < 1e-6


def test_normalized_residual():
    """Normalization with zero volatility returns 0."""
    assert normalized_residual(0.1, 0.0) == 0.0
    assert normalized_residual(0.05, 0.01) == 5.0
