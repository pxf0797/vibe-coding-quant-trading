"""Taylor expansion for price trajectory prediction.

Given a frozen snapshot (P0, V, A) at t0, expand to 3rd order
to predict price at any future time t.
"""
import numpy as np
from src.math.cubic import fit_cubic


def taylor_expand(
    f_derivatives: tuple[float, float, float],
    x0: float,
    n_terms: int = 3,
) -> np.ndarray:
    """Expand Taylor series from derivatives at x0.

    f_derivatives = (f(x0), f'(x0), f''(x0))
    Returns coefficients for 0th, 1st, 2nd order terms (up to n_terms).
    """
    f0, f1, f2 = f_derivatives
    coeffs = [f0, f1, f2 / 2.0]  # f''/2! for quadratic term
    if n_terms >= 3:
        # Cubic term defaults to 0 — filled by fit_cubic from data
        coeffs.append(0.0)
    return np.array(coeffs[: n_terms + 1])


def compute_trajectory(
    snapshot: tuple[float, float, float, float],
    horizon_minutes: float = 60.0,
    n_points: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate predicted price series from a frozen snapshot.

    Args:
        snapshot: (P0, V, A, t0) — frozen at market entry.
        horizon_minutes: prediction horizon in minutes.
        n_points: number of discrete prediction points.

    Returns:
        (times, prices) arrays of shape (n_points,).
    """
    P0, V, A, t0 = snapshot

    # Build synthetic trajectory: cubic with P(t0)=P0, P'(t0)=V, P''(t0)=A
    # y = (A/2)*x² + V*x + P0 where x = t - t0
    times = np.linspace(t0, t0 + horizon_minutes, n_points)
    x_rel = times - t0

    # Velocity is always decaying (assumption: mean-reversion)
    # Use quadratic + cubic damping: P(t) = P0 + V*x + (A/2)*x² + (jerk)*x³
    # jerk estimated as -V/horizon² (damping term to drive toward reversion)
    jerk = -V / (horizon_minutes**2) if abs(V) > 1e-9 else -A / horizon_minutes * 0.1
    if abs(jerk) < 1e-12:
        jerk = -0.001 * np.sign(A) if abs(A) > 1e-12 else 0.0

    prices = P0 + V * x_rel + (A / 2.0) * x_rel**2 + jerk * x_rel**3

    return times, prices
