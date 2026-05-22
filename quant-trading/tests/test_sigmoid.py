"""Tests for sigmoid functions."""
import numpy as np
from src.math.sigmoid import sigmoid, confidence, position_scale


def test_sigmoid_range():
    """Sigmoid output must be in [0, 1]."""
    x = np.array([-100, -10, 0, 10, 100])
    out = sigmoid(x)
    assert np.all(out >= 0) and np.all(out <= 1)


def test_sigmoid_centered():
    """Sigmoid(0) should be 0.5."""
    assert abs(sigmoid(np.array([0.0]))[0] - 0.5) < 1e-6


def test_confidence_monotonic():
    """Larger residual → lower confidence."""
    c1 = confidence(0.01, alpha=5.0)
    c2 = confidence(0.5, alpha=5.0)
    assert c1 > c2


def test_position_scale_output():
    """position_scale returns a float in [0, 1]."""
    ps = position_scale(0.0)
    assert isinstance(ps, float)
    assert 0.0 <= ps <= 1.0
