"""Entry pipeline: detect turning points and freeze snapshots.

Simplified KV/KA-based entry: velocity reversal + acceleration support
indicate a local bottom (for longs). Full GA evolution omitted — use
velocity sign-change + acceleration check as pragmatic proxy.
"""
import numpy as np
from src.types import Candle, Snapshot, Order, OrderSide, OrderType


class EntryPipeline:
    """Detect reversals and arm the exit pipeline with a frozen snapshot."""

    def __init__(self, min_velocity: float = -0.001, min_accel: float = 0.0):
        self.min_velocity = min_velocity  # V threshold (negative = falling)
        self.min_accel = min_accel        # A threshold (positive = slowing descent)
        self._prev_close: float | None = None
        self._prev_velocity: float | None = None

    def should_enter(self, candle: Candle) -> bool:
        """Check KV/KA conditions for entry.

        Requires at least one prior candle to compute velocity/acceleration.
        Entry condition: V crosses from below min_velocity toward zero
        AND acceleration turns positive (descent is slowing → reversal signal).
        """
        if self._prev_close is None:
            self._prev_close = candle.close
            self._prev_velocity = 0.0
            return False

        velocity = (candle.close - self._prev_close) / self._prev_close
        accel = velocity - self._prev_velocity if self._prev_velocity is not None else 0.0

        self._prev_close = candle.close
        self._prev_velocity = velocity

        # Signal: velocity was negative, now crossing upward; acceleration positive
        return velocity > self.min_velocity and accel > self.min_accel

    def take_snapshot(self, candle: Candle, prev_candles: list[Candle] | None = None) -> Snapshot:
        """Freeze P0, V, A at entry moment.

        If prev_candles provided, use them for robust V/A estimation.
        Otherwise use internal state.
        """
        if prev_candles and len(prev_candles) >= 3:
            closes = [c.close for c in prev_candles[-3:]] + [candle.close]
            V = (closes[-1] - closes[-2]) / closes[-2]
            # Average acceleration over last 2 steps
            v1 = (closes[-2] - closes[-3]) / closes[-3]
            v2 = (closes[-1] - closes[-2]) / closes[-2]
            A = v2 - v1
        else:
            V = self._prev_velocity or 0.0
            A = 0.0

        return Snapshot(
            price=candle.close,
            velocity=V,
            acceleration=A,
            timestamp=candle.timestamp,
        )

    def create_entry_order(self, candle: Candle, capital: float) -> Order:
        """Generate a market buy order for 10% of capital."""
        amount = capital * 0.1 / candle.close
        return Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            type=OrderType.MARKET,
            amount=amount,
        )
