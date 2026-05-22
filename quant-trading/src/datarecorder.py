"""Data collection layer — extracts tick data from scenario runs.

Replicates the data-generation logic from __main__._run_scenario() to produce
typed TickRecord sequences for the rendering layer, without modifying existing files.
"""
from dataclasses import dataclass, field
import numpy as np
from src.types import Candle
from src.strategy.entry import EntryPipeline
from src.strategy.exit import ExitPipeline
from src.config import load_config


@dataclass
class TickRecord:
    """Complete state snapshot for a single K-line step."""
    idx: int
    timestamp: float
    price: float
    predicted: float
    residual_pct: float
    confidence: float
    decision: str          # hold | take_profit | stop_loss | emergency_exit
    decision_reason: str
    snapshot_price: float
    valley_price: float


@dataclass
class ScenarioResult:
    """Complete result for one scenario run — ready for any renderer."""
    name: str
    records: list[TickRecord] = field(default_factory=list)
    exit_idx: int | None = None
    exit_action: str = ""
    total_ticks: int = 0
    snapshot_price: float = 0.0
    valley_price: float = 0.0
    no_recalc_threshold: float = 0.3
    emergency_divergence: float = 0.05

    def to_legacy_dict(self) -> dict:
        """Convert to dict format compatible with existing plot_scenario()."""
        return {
            "name": self.name,
            "times": [r.idx for r in self.records],
            "actuals": [r.price for r in self.records],
            "predicted": [r.predicted for r in self.records],
            "snapshot_price": self.snapshot_price,
            "valley_price": self.valley_price,
            "residuals": [r.residual_pct for r in self.records],
            "confidences": [r.confidence for r in self.records],
            "exit_idx": self.exit_idx,
            "exit_action": self.exit_action,
            "no_recalc_threshold": self.no_recalc_threshold,
            "emergency_divergence": self.emergency_divergence,
        }


class ScenarioRunner:
    """Orchestrates Entry→Arm→Tick loop→TickRecord[] pipeline.

    Usage:
        runner = ScenarioRunner()
        result = runner.run_scenario_1_normal()
        for r in runner.run_all():
            print(f"{r.name}: {r.exit_action} at tick {r.exit_idx}")
    """

    def __init__(self, cfg_override: dict | None = None):
        self._base_overrides = cfg_override or {}

    # ── Public API ───────────────────────────────────────────────────

    def run_scenario_1_normal(self) -> ScenarioResult:
        """Normal take profit — price descends to valley gracefully."""
        return self._execute(
            "1-Normal Take Profit",
            _make_normal_candles(),
            {"emergency_divergence": 0.05},
        )

    def run_scenario_2_divergence(self) -> ScenarioResult:
        """Divergence stop loss — price reverses sharply upward."""
        return self._execute(
            "2-Divergence Stop Loss",
            _make_divergence_candles(),
            {"emergency_divergence": 0.05},
        )

    def run_scenario_3_emergency(self) -> ScenarioResult:
        """Emergency exit — price spikes 8% in one K-line."""
        return self._execute(
            "3-Emergency Exit",
            _make_emergency_candles(),
            {"emergency_divergence": 0.05},
        )

    def run_all(self) -> list[ScenarioResult]:
        return [
            self.run_scenario_1_normal(),
            self.run_scenario_2_divergence(),
            self.run_scenario_3_emergency(),
        ]

    def run_scenario_5_head_shoulders(self) -> ScenarioResult:
        """场景5: 头肩顶做空 — 经典技术形态 + 止盈"""
        from src.datagen import head_and_shoulders
        candles = head_and_shoulders(n=80, base=100.0, amplitude=10.0, seed=42)
        return self._execute(
            "5-Head and Shoulders Top",
            candles,
            {"emergency_divergence": 0.05},
        )

    def run_scenario_6_overfit_trap(self) -> tuple[ScenarioResult, ScenarioResult]:
        """场景6: 过拟合陷阱 — 训练集完美 vs 测试集崩溃"""
        from src.datagen import overfit_trap_pair
        train_candles, test_candles = overfit_trap_pair(n=100)
        cfg = {"emergency_divergence": 0.05}
        return (
            self._execute("6-Overfit Trap (Train)", train_candles, cfg),
            self._execute("6-Overfit Trap (Test)", test_candles, cfg),
        )

    def run_scenario_7_multi_coin(self) -> list[ScenarioResult]:
        """场景7: 多币种并发平仓 — BTC/ETH/SOL同时触发"""
        from src.datagen import spike_crash, v_reversal, staircase_decline
        cfg = {"emergency_divergence": 0.05}
        btc = spike_crash(n=60, base=100.0, spike_idx=35, crash_pct=8.0, seed=42)
        eth = v_reversal(n=60, base=95.0, drop=12.0, symmetry=0.6, seed=43)
        sol = staircase_decline(n=80, base=50.0, steps=4, drop_per_step=1.5, seed=44)
        return [
            self._execute("7-Multi Coin BTC", btc, cfg),
            self._execute("7-Multi Coin ETH", eth, cfg),
            self._execute("7-Multi Coin SOL", sol, cfg),
        ]

    # ── Internal ─────────────────────────────────────────────────────

    def _execute(
        self,
        name: str,
        candles: list[Candle],
        cfg_override: dict,
    ) -> ScenarioResult:
        """Run the full Entry→Arm→Tick pipeline for a candle sequence.

        Mirrors the logic in __main__._run_scenario() exactly — same seed,
        same formulae, same control flow — but collects TickRecord objects.
        """
        cfg = load_config()
        # Merge base + scenario-specific overrides
        for k, v in {**self._base_overrides, **cfg_override}.items():
            setattr(cfg.exit, k, v)

        entry = EntryPipeline()
        exit_pipe = ExitPipeline(
            min_profit_threshold=cfg.exit.min_profit_threshold,
            dynamic_gravity_alpha=cfg.exit.dynamic_gravity_alpha,
            no_recalc_threshold=cfg.exit.no_recalc_threshold,
            half_life_minutes=cfg.exit.half_life_minutes,
            emergency_divergence=cfg.exit.emergency_divergence,
            timeout_hours=cfg.exit.timeout_hours,
            tick_size=cfg.exit.tick_size,
            step_size=cfg.exit.step_size,
        )

        # ── Scan for entry point ──
        armed, entry_idx = False, -1
        for i, c in enumerate(candles):
            if not armed and entry.should_enter(c):
                snap = entry.take_snapshot(c)
                exit_pipe.arm(snap)
                armed, entry_idx = True, i
                break

        if not armed:
            c = candles[len(candles) // 3]
            snap = entry.take_snapshot(c)
            exit_pipe.arm(snap)
            entry_idx = len(candles) // 3

        sn = exit_pipe.snapshot
        tr = exit_pipe.trajectory
        snap_price = sn.price
        valley = tr.valley_price if tr else sn.price

        # ── Tick loop ──
        records: list[TickRecord] = []
        exit_idx = None
        exit_action = "hold"

        for i in range(entry_idx + 1, len(candles)):
            c = candles[i]
            decision = exit_pipe.update(c.close, c.timestamp)
            pred = exit_pipe.trajectory
            if pred:
                priced = (
                    pred.coeffs[0] * (c.timestamp - pred.t0) ** 3
                    + pred.coeffs[1] * (c.timestamp - pred.t0) ** 2
                    + pred.coeffs[2] * (c.timestamp - pred.t0)
                    + pred.coeffs[3]
                )
            else:
                priced = c.close
            r_pct = (c.close - priced) / sn.price * 100

            records.append(TickRecord(
                idx=len(records),
                timestamp=c.timestamp,
                price=c.close,
                predicted=priced,
                residual_pct=r_pct,
                confidence=decision.confidence,
                decision=decision.action,
                decision_reason=decision.reason,
                snapshot_price=snap_price,
                valley_price=valley,
            ))

            if decision.action != "hold":
                exit_idx = len(records) - 1
                exit_action = decision.action
                break

        if exit_idx is None and records:
            exit_idx = len(records) - 1
            exit_action = "(untriggered)"

        return ScenarioResult(
            name=name,
            records=records,
            exit_idx=exit_idx,
            exit_action=exit_action,
            total_ticks=len(records),
            snapshot_price=snap_price,
            valley_price=valley,
            no_recalc_threshold=cfg.exit.no_recalc_threshold,
            emergency_divergence=cfg.exit.emergency_divergence,
        )


# ── Candle generators (exact copies from __main__.py) ──────────────

def _make_normal_candles() -> list[Candle]:
    """Scenario 1: smooth descent toward valley."""
    np.random.seed(42)
    n = 80
    base = 100.0
    trend = np.linspace(0, -5, n)
    noise = np.random.randn(n) * 0.2
    prices = base + trend + noise
    prices[-25:] = base - 4.5 + np.linspace(0, -0.5, 25) + np.random.randn(25) * 0.1
    return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1,
                   close=p, volume=10.0) for i, p in enumerate(prices)]


def _make_divergence_candles() -> list[Candle]:
    """Scenario 2: mild descent then sharp reversal upward."""
    np.random.seed(99)
    n = 60
    base = 100.0
    trend = np.linspace(0, -2, n)
    noise = np.random.randn(n) * 0.15
    prices = base + trend + noise
    prices[-20:] = base - 1.5 + np.linspace(0, 6.0, 20) + np.random.randn(20) * 0.2
    return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1,
                   close=p, volume=10.0) for i, p in enumerate(prices)]


def _make_emergency_candles() -> list[Candle]:
    """Scenario 3: calm market then 8% spike at index 35."""
    np.random.seed(7)
    n = 60
    base = 100.0
    trend = np.linspace(0, -0.5, n)
    noise = np.random.randn(n) * 0.1
    prices = base + trend + noise
    prices[35] = base + 8.0
    return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1,
                   close=p, volume=10.0) for i, p in enumerate(prices)]
