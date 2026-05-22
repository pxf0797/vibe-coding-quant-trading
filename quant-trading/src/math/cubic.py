"""Cubic polynomial fitting for local price trajectory prediction.

Taylor expansion → degree reduction → cubic equation fits local price path.
ax³ + bx² + cx + d, where x is relative time from t0.
"""
import numpy as np


def fit_cubic(t_rel: np.ndarray, y: np.ndarray) -> tuple:
    """Fit cubic: y = a*x³ + b*x² + c*x + d. Returns (a, b, c, d)."""
    coeffs = np.polyfit(t_rel, y, deg=3)
    a, b, c, d = coeffs[0], coeffs[1], coeffs[2], coeffs[3]
    return (a, b, c, d)


def predict(coeffs: tuple, t: float, t0: float) -> float:
    """Evaluate cubic at absolute time t, given anchor time t0."""
    a, b, c, d = coeffs
    x = t - t0
    return a * x**3 + b * x**2 + c * x + d


def derivative_at(coeffs: tuple, t: float, t0: float) -> float:
    """First derivative of cubic at time t: 3a*x² + 2b*x + c."""
    a, b, c, _ = coeffs
    x = t - t0
    return 3 * a * x**2 + 2 * b * x + c


def find_valley(coeffs: tuple, t0: float, horizon: float = 60.0) -> dict | None:
    """Find local minimum (valley) within [t0, t0+horizon].

    Solves f'(x)=0 → 3a*x² + 2b*x + c = 0, keeps x where f''(x) > 0.
    Returns {"price": valley_price, "time": valley_time, "x": x_rel} or None.
    """
    a, b, c, d = coeffs
    if abs(a) < 1e-12:
        # Degenerate: quadratic or linear, check boundary
        return None

    # Solve 3a*x² + 2b*x + c = 0
    A = 3 * a
    B = 2 * b
    C = c
    disc = B**2 - 4 * A * C

    if disc < 0:
        return None

    sqrt_disc = np.sqrt(disc)
    x1 = (-B + sqrt_disc) / (2 * A)
    x2 = (-B - sqrt_disc) / (2 * A)

    best = None
    for x in (x1, x2):
        if x <= 0 or x > horizon:
            continue
        # Second derivative: 6a*x + 2b > 0 → convex (valley)
        if 6 * a * x + 2 * b > 0:
            price = a * x**3 + b * x**2 + c * x + d
            if best is None or price < best["price"]:
                best = {"price": price, "time": t0 + x, "x_rel": x}

    return best
