"""Residual computation and EMA smoothing for exit decision.

Residual = actual_price - predicted_price.
EMA-smoothed with configurable half-life.
Normalized by snapshot volatility for consistent thresholding.
"""
import numpy as np


def compute_residual(actual: np.ndarray | float, predicted: np.ndarray | float) -> np.ndarray:
    """Raw residual: actual minus predicted."""
    return np.asarray(actual) - np.asarray(predicted)


def ema_smooth(residual_series: list[float] | np.ndarray, halflife: float = 15.0) -> float:
    """Exponentially-weighted moving average with given half-life.

    Weights decay such that a value halflife steps ago contributes 0.5 weight.
    Returns the latest EMA value.
    """
    if len(residual_series) == 0:
        return 0.0
    series = np.asarray(residual_series, dtype=np.float64)
    alpha = 1.0 - np.exp(-np.log(2) / halflife)  # decay factor per observation
    weights = np.exp(-np.log(2) * np.arange(len(series))[::-1] / halflife)
    weights /= weights.sum()
    return float(np.dot(series, weights))


def normalized_residual(
    residual: float,
    snapshot_volatility: float,
) -> float:
    """Normalize residual by entry-point volatility for fair comparison.

    Returns a unitless normalized value — cross-market comparable.
    """
    if snapshot_volatility < 1e-12:
        return 0.0
    return abs(residual) / snapshot_volatility
