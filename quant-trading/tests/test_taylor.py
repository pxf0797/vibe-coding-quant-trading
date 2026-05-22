"""Tests for Taylor expansion and trajectory computation."""
import numpy as np
from src.math.taylor import taylor_expand, compute_trajectory


def test_taylor_expand_constant():
    """Taylor of constant function: f=1, f'=0, f''=0 → [1, 0, 0]."""
    coeffs = taylor_expand((1.0, 0.0, 0.0), x0=0.0, n_terms=3)
    assert np.allclose(coeffs, [1.0, 0.0, 0.0, 0.0])


def test_compute_trajectory_shape():
    """Trajectory should have correct output shape and start at P0."""
    snapshot = (100.0, -0.1, 0.02, 10.0)
    times, prices = compute_trajectory(snapshot, horizon_minutes=60, n_points=100)
    assert len(times) == 100
    assert len(prices) == 100
    assert abs(prices[0] - 100.0) < 1e-6  # starts at P0
