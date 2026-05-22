"""K-patch engine: macro gate → slice → patch for event-driven backtesting.

Instead of replaying every candle, filters to high-signal events,
slices context windows around them, and concatenates for efficient backtest.
"""
import numpy as np
from src.types import Candle


class KPatchEngine:
    """Macro-gate filter → slice around events → patch together."""

    def __init__(
        self,
        gate_rise_pct: float = 0.03,     # >3% rise triggers gate
        window_before: int = 30,
        window_after: int = 30,
    ):
        self.gate_rise_pct = gate_rise_pct
        self.window_before = window_before
        self.window_after = window_after

    def macro_gate_filter(self, candles: list[Candle]) -> list[int]:
        """Find indices where a macro event is detected.

        Simple gate: price rise over N candles exceeds threshold.
        """
        events: list[int] = []
        for i in range(5, len(candles)):
            rise = (candles[i].close - candles[i - 5].close) / candles[i - 5].close
            if rise > self.gate_rise_pct:
                events.append(i)
        return events

    def slice_events(self, candles: list[Candle], event_indices: list[int]) -> list[list[Candle]]:
        """Extract context windows [idx-before, idx+after] for each event."""
        slices: list[list[Candle]] = []
        for idx in event_indices:
            start = max(0, idx - self.window_before)
            end = min(len(candles), idx + self.window_after)
            slices.append(candles[start:end])
        return slices

    def patch_slices(self, slices: list[list[Candle]]) -> list[Candle]:
        """Concatenate slices into a single timeline, dedup overlapping candles."""
        seen: set[float] = set()
        patched: list[Candle] = []
        for slc in slices:
            for c in slc:
                if c.timestamp not in seen:
                    seen.add(c.timestamp)
                    patched.append(c)
        return sorted(patched, key=lambda c: c.timestamp)

    def run_kpatch_backtest(
        self, candles: list[Candle], strategy
    ) -> list[dict]:
        """Full K-patch pipeline: gate → slice → patch → run strategy."""
        events = self.macro_gate_filter(candles)
        slices = self.slice_events(candles, events)
        patched = self.patch_slices(slices)

        results: list[dict] = []
        for c in patched:
            orders = strategy.on_candle(c)
            for o in orders:
                results.append({
                    "timestamp": c.timestamp,
                    "price": c.close,
                    "side": o.side.value,
                    "amount": o.amount,
                })
        return results
