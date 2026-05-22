"""SIGMOID functions for position sizing and confidence mapping."""
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """S-shaped function for continuous [0,1] mapping. Clip to avoid overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def confidence(residual_norm: float, alpha: float = 5.0) -> float:
    """Map residual norm → confidence via negative sigmoid.

    Smaller residual → higher confidence. alpha controls steepness.
    """
    return float(sigmoid(np.array([-alpha * residual_norm]))[0])


def position_scale(signal_strength: float) -> float:
    """Map signal strength → position ratio [0, 1]."""
    return float(sigmoid(np.array([signal_strength]))[0])
