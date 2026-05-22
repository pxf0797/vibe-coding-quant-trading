"""Demo financial data generators — pattern skeletons, noise layers, trigger controls.

Architecture: price(t) = skeleton(t) + microstructure_noise(t)
  skeleton: precise shape from CubicSpline / piecewise functions
  noise:    GARCH volatility clustering, Student-t fat tails, bid-ask bounce

All generators return list[Candle] for direct use with ScenarioRunner._execute().
"""

import numpy as np
from scipy.interpolate import CubicSpline
from src.types import Candle


def _to_candles(prices: np.ndarray, start_ts: float = 0.0) -> list[Candle]:
    """Convert clean price sequence to Candle list with minimal OHLC spread."""
    return [Candle(timestamp=start_ts + float(i), open=p, high=p + 0.1,
                   low=p - 0.1, close=p, volume=10.0) for i, p in enumerate(prices)]


# ══════════════════════════════════════════════════════════════════════════════
# 1.1  Pattern Generators  (each returns list[Candle])
# ══════════════════════════════════════════════════════════════════════════════

def head_and_shoulders(n: int = 80, base: float = 100.0, amplitude: float = 10.0,
                       seed: int = 42) -> list[Candle]:
    """Head & shoulders top — left shoulder → head → right shoulder → neckline break."""
    np.random.seed(seed)
    t_ctrl = np.array([0, n * 0.15, n * 0.25, n * 0.38, n * 0.50, n * 0.63, n - 1])
    start_p = base + amplitude * 0.3
    p_ctrl = np.array([
        start_p,                           # origin
        base + amplitude,                  # left shoulder peak
        start_p - amplitude * 0.2,         # neckline pullback
        base + amplitude * 1.5,            # head peak (global max)
        start_p - amplitude * 0.2,         # neckline (left == right valley)
        base + amplitude,                  # right shoulder peak (< head, ≈ left)
        base - amplitude * 0.5,            # neckline breakdown
    ])
    cs = CubicSpline(t_ctrl, p_ctrl, bc_type='natural')
    return _to_candles(cs(np.arange(n)))


def v_reversal(n: int = 60, base: float = 100.0, drop: float = 15.0,
               symmetry: float = 0.5, seed: int = 42) -> list[Candle]:
    """V-shaped reversal — sharp drop → point bottom → sharp rally.

    symmetry > 0.5: faster drop, slower recovery
    symmetry < 0.5: slower drop, faster recovery
    """
    np.random.seed(seed)
    n1, n2 = int(n * 0.4), n - int(n * 0.4)
    k_down = 2.0 * (1 - symmetry) + 0.5
    k_up = 2.0 * symmetry + 0.5
    trough, end_price = base - drop, base + drop * 0.5
    seg1 = base - (base - trough) * np.linspace(0, 1, n1) ** k_down
    seg2 = trough + (end_price - trough) * np.linspace(0, 1, n2) ** k_up
    return _to_candles(np.concatenate([seg1, seg2]))


def staircase_decline(n: int = 80, base: float = 100.0, steps: int = 4,
                      drop_per_step: float = 2.0, seed: int = 42) -> list[Candle]:
    """Staircase decline — drop → consolidation → drop → consolidation → drop."""
    np.random.seed(seed)
    prices = np.zeros(n)
    idx = 0
    for i in range(steps):
        step_len = n // steps if i < steps - 1 else n - idx
        decline_n = max(1, int(step_len * 0.3))
        flat_n = step_len - decline_n
        step_base = base - i * drop_per_step
        seg1 = np.linspace(step_base, step_base - drop_per_step * 0.8, decline_n)
        seg2 = step_base - drop_per_step * 0.8 + \
               np.sin(np.linspace(0, np.pi * 0.5, flat_n)) * 0.3
        prices[idx:idx + decline_n] = seg1
        prices[idx + decline_n:idx + step_len] = seg2
        idx += step_len
    return _to_candles(prices)


def spike_crash(n: int = 60, base: float = 100.0, spike_idx: int = 35,
                crash_pct: float = 8.0, seed: int = 42) -> list[Candle]:
    """Spike crash — normal drift → sudden X% drop → trigger network cut."""
    np.random.seed(seed)
    trend = base + np.linspace(0, -0.5, n)
    prices = trend + np.random.randn(n) * 0.2
    pre = prices[spike_idx]
    prices[spike_idx] = pre * (1 - crash_pct / 100)
    if spike_idx + 1 < n:
        prices[spike_idx + 1] = pre * 0.97
    return _to_candles(prices)


# ══════════════════════════════════════════════════════════════════════════════
# 1.2  Noise Adders  (each operates on np.ndarray, returns np.ndarray)
# ══════════════════════════════════════════════════════════════════════════════

def add_garch_noise(prices: np.ndarray, omega: float = 0.01, alpha: float = 0.1,
                    beta: float = 0.85, seed: int = 42) -> np.ndarray:
    """GARCH(1,1) volatility-clustering noise. sigma2(t) = omega + alpha*eps2 + beta*sigma2."""
    rng = np.random.RandomState(seed)
    n = len(prices)
    sigma2 = np.zeros(n)
    epsilon = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        sigma2[t] = omega + alpha * epsilon[t - 1] ** 2 + beta * sigma2[t - 1]
        epsilon[t] = rng.randn() * np.sqrt(sigma2[t])
    return prices + epsilon


def add_fat_tail_noise(prices: np.ndarray, scale: float = 0.3, df: float = 4.0,
                       seed: int = 42) -> np.ndarray:
    """Student-t distributed fat-tail noise. Lower df = heavier tails."""
    rng = np.random.RandomState(seed)
    raw = rng.standard_t(df, size=len(prices))
    t_var = df / (df - 2) if df > 2 else 10.0
    noise = raw * np.sqrt(scale ** 2 / t_var)
    return prices + noise


def add_microstructure_noise(prices: np.ndarray, spread: float = 0.02,
                             seed: int = 42) -> np.ndarray:
    """Bid-ask bounce + price clustering toward round numbers."""
    rng = np.random.RandomState(seed)
    n = len(prices)
    result = np.copy(prices)
    # Bid-ask bounce
    side = 1
    for i in range(1, n):
        if rng.random() < 0.4:
            side *= -1
        result[i] = prices[i] + side * spread / 2
    # Price clustering: attract toward nearest 0.5
    for i in range(n):
        nearest = round(result[i] * 2) / 2
        result[i] = result[i] * 0.95 + nearest * 0.05
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 1.3  Trigger Enforcers  (guarantee specific exit conditions are met)
# ══════════════════════════════════════════════════════════════════════════════

def ensure_take_profit(prices: np.ndarray, target_idx: int,
                       target_price: float) -> np.ndarray:
    """Guarantee price at target_idx precisely hits target_price (Rule 1)."""
    result = np.copy(prices)
    result[target_idx] = target_price
    return result


def ensure_confidence_decay(residuals: np.ndarray,
                            decay_rate: float = 0.02) -> np.ndarray:
    """Ensure monotonically increasing |residuals| so confidence drops below 0.3 (Rule 3)."""
    n = len(residuals)
    result = np.copy(residuals)
    min_abs = max(abs(result[0]), 0.05) + decay_rate * np.arange(n)
    sgn = np.sign(result)
    sgn[sgn == 0] = 1
    result = np.maximum(np.abs(result), min_abs) * sgn
    return result


def ensure_emergency_spike(prices: np.ndarray, spike_idx: int,
                           crash_pct: float = 8.0) -> np.ndarray:
    """Guarantee >5% plunge at spike_idx (Rule 5)."""
    result = np.copy(prices)
    result[spike_idx] = result[spike_idx] * (1 - crash_pct / 100)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 1.4  Overfit Trap Data Pair
# ══════════════════════════════════════════════════════════════════════════════

def overfit_trap_pair(n: int = 100) -> tuple[list[Candle], list[Candle]]:
    """Generate (train, test) pair with identical skeleton but different noise models.

    Train: low-frequency periodic noise (GA can learn it perfectly)
    Test:  high-frequency random noise + trend reversal (GA parameters collapse)
    """
    t = np.arange(n)
    skeleton = 100 + 10 * np.sin(2 * np.pi * t / n * 0.5) + 5 * np.sin(2 * np.pi * t / n * 2)

    # Train set — low-frequency periodic noise
    np.random.seed(42)
    low_freq = (3 * np.sin(2 * np.pi * t / 60) + 2 * np.sin(2 * np.pi * t / 35) +
                1.5 * np.sin(2 * np.pi * t / 22))
    train_prices = skeleton + low_freq + np.random.randn(n) * 0.3

    # Test set — high-frequency random + trend reversal
    np.random.seed(99)
    high_freq = np.random.randn(n) * 2.0
    for pos in np.random.choice(n, 5, replace=False):
        high_freq[pos] += np.random.randn() * 8.0
    reversal = np.zeros(n)
    reversal[n // 2:] = -np.linspace(0, 8, n - n // 2)
    test_prices = skeleton + high_freq + reversal

    return _to_candles(train_prices), _to_candles(test_prices)
