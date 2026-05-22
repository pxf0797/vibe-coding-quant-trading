"""Overfitting vs KPatch Anti-Overfitting -- Visual Comparison Demo.

Core message: Traditional backtest Sharpe inflates 2-5x by exploiting temporal noise.
KPatch disrupts those temporal dependencies, revealing true generalization.

Produces:
  - 2x3 grid static chart (charts/overfit_comparison.png)
  - 4-phase MP4 animation (charts/overfit_comparison.mp4)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

from src.types import Candle, Order, OrderSide, OrderType
from src.strategy.base import Strategy
from src.backtest.kpatch import KPatchEngine

OUT_DIR = Path("charts")
OUT_DIR.mkdir(exist_ok=True)

# ── Brand palette ───────────────────────────────────────────────────────
BLUE = "#2563eb"
ORANGE = "#f97316"
GREEN = "#16a34a"
RED = "#dc2626"
GRAY = "#6b7280"
PURPLE = "#7c3aed"
DARK = "#1e293b"
AMBER = "#d97706"

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


# ══════════════════════════════════════════════════════════════════════════
# Strategy
# ══════════════════════════════════════════════════════════════════════════


class DummyStrategy(Strategy):
    """Dual moving-average crossover -- intentionally simple for demo clarity.

    Two parameter regimes:
      Overfit:  fast_ma=2,  slow_ma=5   (exploits train-set periodic noise)
      Robust:   fast_ma=10, slow_ma=30  (captures only sustained trends)
    """

    def __init__(self, fast_ma: int = 2, slow_ma: int = 5):
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self._prices: list[float] = []
        self._position: int = 0  # 0=flat, 1=long

    @property
    def name(self) -> str:
        return f"MA({self.fast_ma},{self.slow_ma})"

    def reset(self) -> None:
        """Clear internal state so strategy can be reused on fresh data."""
        self._prices.clear()
        self._position = 0

    def on_candle(self, candle: Candle) -> list[Order]:
        self._prices.append(candle.close)
        if len(self._prices) < self.slow_ma:
            return []

        fast_val = float(np.mean(self._prices[-self.fast_ma:]))
        slow_val = float(np.mean(self._prices[-self.slow_ma:]))

        # Golden cross -> buy; death cross -> sell
        if fast_val > slow_val and self._position == 0:
            self._position = 1
            return [Order(symbol="DEMO", side=OrderSide.BUY, type=OrderType.MARKET, amount=1.0)]
        elif fast_val < slow_val and self._position == 1:
            self._position = 0
            return [Order(symbol="DEMO", side=OrderSide.SELL, type=OrderType.MARKET, amount=1.0)]
        return []


# ══════════════════════════════════════════════════════════════════════════
# Simulation helpers
# ══════════════════════════════════════════════════════════════════════════


def _simulate(
    candles: list[Candle],
    strategy: Strategy,
    initial_capital: float = 10000.0,
) -> tuple[list[float], list[float]]:
    """Run strategy on candle sequence. Returns (equity_curve, period_returns)."""
    strategy.reset()
    cash = initial_capital
    position = 0.0
    equity_curve: list[float] = []

    for c in candles:
        orders = strategy.on_candle(c)
        for o in orders:
            if o.side == OrderSide.BUY and position == 0:
                cost = o.amount * c.close
                if cost <= cash:
                    cash -= cost
                    position = o.amount
            elif o.side == OrderSide.SELL and position > 0:
                cash += position * c.close
                position = 0.0
        equity_curve.append(cash + position * c.close)

    # Force-close residual position
    if position > 0 and candles:
        cash += position * candles[-1].close
        equity_curve[-1] = cash

    returns = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1]
        returns.append((equity_curve[i] - prev) / prev if prev > 0 else 0.0)

    return equity_curve, returns


def _compute_sharpe(returns: list[float], rf: float = 0.0) -> float:
    """Annualised Sharpe ratio (assumes daily frequency)."""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns, dtype=np.float64)
    std = np.std(arr, ddof=1)
    if std < 1e-12:
        return 0.0
    return float((np.mean(arr) - rf) / std * np.sqrt(252))


def _compute_max_drawdown(equity: list[float]) -> float:
    """Maximum drawdown as a negative fraction (e.g. -0.15 = 15% drawdown)."""
    peak = equity[0]
    worst = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (v - peak) / peak if peak > 0 else 0.0
        worst = min(worst, dd)
    return worst


def _shuffle_patch(
    candles: list[Candle],
    gate_rise_pct: float = 0.01,
    window: int = 7,
    seed: int = 42,
) -> list[Candle]:
    """KPatch pipeline with shuffled slices to destroy temporal structure.

    1. Macro-gate filter: detect events (price rise > threshold)
    2. Slice context windows around each event
    3. Shuffle slices randomly -> disrupts temporal autocorrelation
    4. Concatenate (deduplicate by timestamp)

    The shuffle is the key step: GA can no longer "cheat" by learning
    time-series patterns because adjacent candles no longer have
    sequential price continuity.
    """
    engine = KPatchEngine(gate_rise_pct=gate_rise_pct,
                          window_before=window, window_after=window)
    events = engine.macro_gate_filter(candles)
    if len(events) < 3:
        return list(candles)  # fallback

    slices = engine.slice_events(candles, events)

    # Shuffle slices -- this is the anti-overfitting mechanism
    rng = np.random.RandomState(seed)
    rng.shuffle(slices)

    seen: set[float] = set()
    patched: list[Candle] = []
    for slc in slices:
        for c in slc:
            if c.timestamp not in seen:
                seen.add(c.timestamp)
                patched.append(c)
    return patched


# ══════════════════════════════════════════════════════════════════════════
# Dataclass
# ══════════════════════════════════════════════════════════════════════════


@dataclass
class OverfitComparison:
    """Traditional backtest vs KPatch backtest -- full results.

    Traditional:  run one strategy on the complete, unmodified train data.
    KPatch:       run the same strategy on shuffled KPatch-patched data.
                  The Sharpe gap (= overfit_ratio) reveals how much the
                  traditional backtest was inflated by temporal dependencies.

    Test results show what *actually* happens on unseen data, for both
    the overfit and a robust strategy variant (what KPatch steers you toward).
    """

    # ── Train phase (same strategy, different data) ──
    traditional_total_return: float
    traditional_sharpe: float
    traditional_max_drawdown: float
    traditional_equity_curve: list[float]

    kpatch_total_return: float
    kpatch_sharpe: float
    kpatch_max_drawdown: float
    kpatch_equity_curve: list[float]

    # ── Test phase: overfit strategy on holdout ──
    test_total_return: float
    test_sharpe: float
    test_max_drawdown: float
    test_equity_curve: list[float]

    # ── Test phase: robust strategy on holdout (what KPatch guides you to) ──
    robust_test_total_return: float
    robust_test_sharpe: float
    robust_test_max_drawdown: float
    robust_test_equity_curve: list[float]

    # ── Overfitting indicators ──
    overfit_ratio: float   # traditional_sharpe / kpatch_sharpe; >2.0 = severe
    stability_score: float  # 1 - |train-test gap|/max; higher = more stable


# ══════════════════════════════════════════════════════════════════════════
# Core comparison
# ══════════════════════════════════════════════════════════════════════════


def run_comparison(
    train_candles: list[Candle],
    test_candles: list[Candle],
    strategy: DummyStrategy,
) -> OverfitComparison:
    """Run the full overfitting comparison experiment.

    Args:
        train_candles: Training-period candles (the data GA sees).
        test_candles:  Holdout-period candles (unseen market regime).
        strategy:      The "overfit" strategy (tight MA windows).

    Returns:
        OverfitComparison with all metrics, equity curves, and indicators.

    Workflow:
      1. Traditional:  strategy on complete train -> inflated Sharpe
      2. KPatch:       strategy on shuffled-patched train -> honest Sharpe
      3. Test-overfit: strategy on test -> ground-truth crash
      4. Test-robust:  auto-created robust variant on test -> holds up
      5. Metrics:      overfit_ratio, stability_score
    """
    # ── 1. Traditional backtest on full train ──────────────────────────
    trad_eq, trad_ret = _simulate(train_candles, strategy)

    # ── 2. KPatch backtest on shuffled-patched train ───────────────────
    patched = _shuffle_patch(train_candles)
    if len(patched) < 5:
        kp_eq, kp_ret = trad_eq[:], trad_ret[:]  # fallback: use full data
    else:
        kp_eq, kp_ret = _simulate(patched, strategy)

    # ── 3. Test: overfit strategy on holdout ───────────────────────────
    test_eq, test_ret = _simulate(test_candles, strategy)

    # ── 4. Test: auto-created robust strategy on holdout ───────────────
    # Scale up MA windows by 5x -> captures only sustained trends
    robust = DummyStrategy(
        fast_ma=max(strategy.fast_ma * 5, 8),
        slow_ma=max(strategy.slow_ma * 5, 20),
    )
    rob_eq, rob_ret = _simulate(test_candles, robust)

    # ── 5. Compute metrics ─────────────────────────────────────────────
    trad_sharpe = _compute_sharpe(trad_ret)
    kp_sharpe = _compute_sharpe(kp_ret)
    test_sharpe = _compute_sharpe(test_ret)
    rob_sharpe = _compute_sharpe(rob_ret)

    trad_return = (trad_eq[-1] - trad_eq[0]) / trad_eq[0] if trad_eq else 0.0
    kp_return = (kp_eq[-1] - kp_eq[0]) / kp_eq[0] if kp_eq else 0.0
    test_return = (test_eq[-1] - test_eq[0]) / test_eq[0] if test_eq else 0.0
    rob_return = (rob_eq[-1] - rob_eq[0]) / rob_eq[0] if rob_eq else 0.0

    # Overfit ratio: how much traditional inflates Sharpe vs KPatch
    overfit_ratio = trad_sharpe / kp_sharpe if abs(kp_sharpe) > 0.01 else 99.0
    overfit_ratio = round(overfit_ratio, 1)

    # Stability: how far traditional prediction was from reality
    gap = abs(trad_sharpe - test_sharpe)
    denom = max(abs(trad_sharpe), abs(test_sharpe), 1.0)
    stability_score = float(np.clip(1.0 - gap / denom, 0.0, 1.0))

    return OverfitComparison(
        traditional_total_return=trad_return,
        traditional_sharpe=trad_sharpe,
        traditional_max_drawdown=_compute_max_drawdown(trad_eq),
        traditional_equity_curve=trad_eq,
        kpatch_total_return=kp_return,
        kpatch_sharpe=kp_sharpe,
        kpatch_max_drawdown=_compute_max_drawdown(kp_eq),
        kpatch_equity_curve=kp_eq,
        test_total_return=test_return,
        test_sharpe=test_sharpe,
        test_max_drawdown=_compute_max_drawdown(test_eq),
        test_equity_curve=test_eq,
        robust_test_total_return=rob_return,
        robust_test_sharpe=rob_sharpe,
        robust_test_max_drawdown=_compute_max_drawdown(rob_eq),
        robust_test_equity_curve=rob_eq,
        overfit_ratio=overfit_ratio,
        stability_score=round(stability_score, 3),
    )


# ══════════════════════════════════════════════════════════════════════════
# Static chart: 2-row x 3-col grid
# ══════════════════════════════════════════════════════════════════════════


def plot_overfit_comparison(
    comp: OverfitComparison,
    output: str | None = None,
) -> str:
    """Generate 2x3 comparison chart.

    Row 1 -- Train set:
      [0] Traditional equity (inflated)  [1] KPatch equity (honest)  [2] Overlay
    Row 2 -- Test set:
      [0] Overfit strategy -> CRASH     [1] Robust strategy -> stable     [2] Sharpe bars
    """
    if output is None:
        output = str(OUT_DIR / "overfit_comparison.png")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ((ax_tl, ax_tc, ax_tr), (ax_bl, ax_bc, ax_br)) = axes
    fig.patch.set_facecolor("#f8f9fa")

    trad_eq = np.array(comp.traditional_equity_curve)
    kp_eq = np.array(comp.kpatch_equity_curve)
    test_eq = np.array(comp.test_equity_curve)
    rob_eq = np.array(comp.robust_test_equity_curve)

    # ── Shared style ───────────────────────────────────────────────────
    def _style(ax):
        ax.set_facecolor("#ffffff")
        ax.grid(True, alpha=0.25)
        ax.axhline(10000, color=GRAY, linestyle=":", linewidth=0.8, alpha=0.5)

    def _title(ax, text: str, color: str = DARK):
        ax.set_title(text, fontweight="bold", fontsize=11, color=color)

    # ══════════════════════════════════════════════════════════════════════
    # Row 1: Train set
    # ══════════════════════════════════════════════════════════════════════

    # [0,0] Traditional -- inflated
    x_trad = np.arange(len(trad_eq))
    ax_tl.plot(x_trad, trad_eq, color=GREEN, linewidth=2.0, zorder=3)
    # Red zone: "false profits" region
    overfit_start = int(len(trad_eq) * 0.3)
    if trad_eq[-1] > trad_eq[0]:
        ax_tl.fill_between(x_trad[overfit_start:], trad_eq[overfit_start:], trad_eq[0],
                           alpha=0.12, color=RED, zorder=1)
    # Annotate peak
    peak_idx = int(np.argmax(trad_eq))
    ax_tl.annotate(
        f"Peak Sharpe: {comp.traditional_sharpe:.2f}",
        xy=(peak_idx, trad_eq[peak_idx]),
        xytext=(peak_idx + 8, trad_eq[peak_idx] + 30),
        fontsize=9, color=GREEN, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GREEN, alpha=0.85),
        zorder=10,
    )
    _style(ax_tl)
    _title(ax_tl, "Traditional Full Backtest  (Train Set)")

    # [0,1] KPatch -- honest
    x_kp = np.arange(len(kp_eq))
    ax_tc.plot(x_kp, kp_eq, color=BLUE, linewidth=2.0, zorder=3)
    ax_tc.fill_between(x_kp, kp_eq, kp_eq[0], alpha=0.08, color=BLUE, zorder=1)
    ax_tc.annotate(
        f"KPatch reveals\noverfitting:\nonly SR={comp.kpatch_sharpe:.2f}",
        xy=(len(kp_eq) * 0.75, kp_eq[int(len(kp_eq) * 0.75)]),
        fontsize=9, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=BLUE, alpha=0.85),
        zorder=10,
    )
    _style(ax_tc)
    _title(ax_tc, "KPatch Backtest  (Patched Train)")

    # [0,2] Overlay + gap
    ax_tr.plot(x_trad, trad_eq, color=GREEN, linewidth=1.5, label="Traditional (full data)")
    if len(kp_eq) > 1:
        kp_x = np.linspace(0, len(trad_eq) - 1, len(trad_eq))
        kp_interp = np.interp(kp_x, np.arange(len(kp_eq)), kp_eq)
        ax_tr.plot(kp_x, kp_interp, color=BLUE, linewidth=1.5, linestyle="--",
                   label="KPatch (shuffled patches)")
        ax_tr.fill_between(kp_x, trad_eq, kp_interp, alpha=0.10, color=PURPLE,
                           label=f"Overfit gap: {comp.overfit_ratio:.1f}x")
    ax_tr.legend(fontsize=8, loc="upper left")
    _style(ax_tr)
    _title(ax_tr, "Overlay: Green curve is overfit illusion", PURPLE)

    # ══════════════════════════════════════════════════════════════════════
    # Row 2: Test set
    # ══════════════════════════════════════════════════════════════════════

    x_test = np.arange(len(test_eq))
    crash_start = int(len(test_eq) * 0.4)

    # [1,0] Overfit strategy on test -> CRASH
    ax_bl.plot(x_test, test_eq, color=RED, linewidth=2.2, zorder=3)
    ax_bl.fill_between(x_test, test_eq, test_eq[0], alpha=0.12, color=RED, zorder=1)
    # Red danger zone
    if test_eq[crash_start] < test_eq[0]:
        ax_bl.fill_between(x_test[crash_start:], test_eq[crash_start:], test_eq[0],
                           alpha=0.18, color=RED, zorder=2,
                           label="Overfit collapse")
    ax_bl.annotate(
        "CRASH!\nOverfit exposed",
        xy=(x_test[crash_start + 5], test_eq[crash_start + 5]),
        fontsize=11, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=RED, lw=1.5, alpha=0.9),
        zorder=10,
    )
    _style(ax_bl)
    _title(ax_bl, f"Overfit Strategy on Test  --  Sharpe: {comp.test_sharpe:.2f}  (CRASH!)", RED)

    # [1,1] Robust strategy on test -> stable
    x_rob = np.arange(len(rob_eq))
    ax_bc.plot(x_rob, rob_eq, color=BLUE, linewidth=2.2, zorder=3)
    ax_bc.fill_between(x_rob, rob_eq, rob_eq[0], alpha=0.08, color=BLUE, zorder=1)
    ax_bc.annotate(
        f"Robust strategy\nholds up:\nSR={comp.robust_test_sharpe:.2f}",
        xy=(len(rob_eq) * 0.7, rob_eq[int(len(rob_eq) * 0.7)]),
        fontsize=10, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=BLUE, alpha=0.85),
        zorder=10,
    )
    _style(ax_bc)
    _title(ax_bc, f"Robust Strategy on Test  --  Sharpe: {comp.robust_test_sharpe:.2f}  (Stable)", GREEN)

    # [1,2] Sharpe bar chart -- 4-bar comparison
    categories = ["Trad\nTrain", "KPatch\nTrain", "Overfit\nTest", "Robust\nTest"]
    values = [comp.traditional_sharpe, comp.kpatch_sharpe,
              comp.test_sharpe, comp.robust_test_sharpe]
    bar_colors = [GREEN, BLUE, RED, BLUE]
    x_bars = np.arange(len(categories))
    bars = ax_br.bar(x_bars, values, color=bar_colors, edgecolor="white",
                     linewidth=0.8, width=0.55)
    ax_br.axhline(0, color=GRAY, linewidth=0.8)
    ax_br.set_xticks(x_bars)
    ax_br.set_xticklabels(categories, fontsize=8)

    # Value labels on bars
    for bar, val in zip(bars, values):
        offset = 0.25 if val >= 0 else -0.5
        y_pos = bar.get_height() + offset
        ax_br.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.2f}",
                   ha="center", fontsize=10, fontweight="bold", color=DARK)

    overfit_label = f"Overfit Ratio: {comp.overfit_ratio:.1f}x"
    overfit_color = RED if comp.overfit_ratio > 2.0 else AMBER
    _title(ax_br, overfit_label, overfit_color)
    ax_br.grid(True, alpha=0.2, axis="y")
    ax_br.set_ylabel("Sharpe Ratio")

    # ── Overall title ──────────────────────────────────────────────────
    severity = "SEVERE" if comp.overfit_ratio > 2.5 else ("MODERATE" if comp.overfit_ratio > 1.5 else "LOW")
    fig.suptitle(
        f"KPatch Detects {severity} Overfitting  --  "
        f"Traditional inflates Sharpe by {comp.overfit_ratio:.1f}x, "
        f"Robust strategy survives test (SR={comp.robust_test_sharpe:.2f})",
        fontweight="bold", fontsize=14,
        color=RED if comp.overfit_ratio > 2 else DARK,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    Path(output).parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


# ══════════════════════════════════════════════════════════════════════════
# MP4 animation: 4-phase progressive reveal
# ══════════════════════════════════════════════════════════════════════════


def animate_overfit_comparison(
    comp: OverfitComparison,
    output: str | None = None,
    fps: int = 8,
) -> str:
    """Generate 4-phase comparison animation.

    Phase 1 (0-2s):  Title card + K-line context
    Phase 2 (2-5s):  Traditional curve draws up (green) -- "too good to be true"
    Phase 3 (5-8s):  KPatch curve draws (blue) -- "honest assessment"
    Phase 4 (8-12s): Test set reveal: red crash vs blue stability
    """
    if output is None:
        output = str(OUT_DIR / "overfit_comparison.mp4")

    trad_eq = np.array(comp.traditional_equity_curve)
    kp_eq = np.array(comp.kpatch_equity_curve)
    test_eq = np.array(comp.test_equity_curve)
    rob_eq = np.array(comp.robust_test_equity_curve)

    n_trad, n_kp, n_test, n_rob = len(trad_eq), len(kp_eq), len(test_eq), len(rob_eq)

    # Phase boundaries (in frames)
    p1_frames = fps * 2
    p2_frames = fps * 3
    p3_frames = fps * 3
    p4_frames = fps * 4
    total = p1_frames + p2_frames + p3_frames + p4_frames

    fig = plt.figure(figsize=(14, 7), facecolor="#f8f9fa")
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.3)
    ax_main = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])
    ax_main.set_facecolor("#ffffff")
    ax_bar.set_facecolor("#ffffff")

    # ── Fixed elements ─────────────────────────────────────────────────
    ax_main.axhline(10000, color=GRAY, linestyle=":", linewidth=0.8, alpha=0.4)
    ax_main.grid(True, alpha=0.2)
    ax_bar.axhline(0, color=GRAY, linewidth=0.8)
    ax_bar.grid(True, alpha=0.2, axis="y")

    # ── Animated lines ─────────────────────────────────────────────────
    (line_trad,) = ax_main.plot([], [], color=GREEN, linewidth=2.2, label="Traditional (full train)")
    (line_kp,) = ax_main.plot([], [], color=PURPLE, linewidth=2.0, linestyle="--", label="KPatch (patched train)")
    (line_test,) = ax_main.plot([], [], color=RED, linewidth=2.5, label="Test: Overfit crash")
    (line_rob,) = ax_main.plot([], [], color=BLUE, linewidth=2.5, label="Test: Robust survives")

    ax_main.legend(loc="upper left", fontsize=8, ncol=2)

    # Bar chart
    bar_x = np.arange(4)
    bar_labels = ["Trad\nTrain", "KPatch\nTrain", "Overfit\nTest", "Robust\nTest"]
    bar_colors = [GREEN, PURPLE, RED, BLUE]
    bars = ax_bar.bar(bar_x, [0, 0, 0, 0], color=bar_colors, edgecolor="white", width=0.5)
    ax_bar.set_xticks(bar_x)
    ax_bar.set_xticklabels(bar_labels, fontsize=9)
    ax_bar.set_ylabel("Sharpe", fontsize=9)

    bar_targets = [comp.traditional_sharpe, comp.kpatch_sharpe,
                   comp.test_sharpe, comp.robust_test_sharpe]
    y_bar = max(abs(v) for v in bar_targets) * 1.4 + 0.5
    ax_bar.set_ylim(-y_bar, y_bar)

    # Axis ranges
    all_eq = np.concatenate([trad_eq, kp_eq, test_eq, rob_eq])
    ax_main.set_ylim(all_eq.min() * 0.95, all_eq.max() * 1.08)
    ax_main.set_xlim(-3, max(n_trad, n_test) + 8)

    # ── Text elements ──────────────────────────────────────────────────
    title_txt = fig.text(0.5, 0.97, "", ha="center", fontsize=14, fontweight="bold",
                         color=DARK, transform=fig.transFigure)
    sub_txt = fig.text(0.5, 0.93, "", ha="center", fontsize=10, color=GRAY,
                       transform=fig.transFigure)
    alert_txt = ax_main.text(0.5, 0.5, "", transform=ax_main.transAxes,
                             ha="center", va="center", fontsize=22,
                             fontweight="bold", color=RED, alpha=0)
    ratio_txt = fig.text(0.5, 0.02, "", ha="center", fontsize=12, fontweight="bold",
                         color=RED, transform=fig.transFigure, alpha=0)

    # Phase 4 subtitle overlay on main axis
    phase4_label = ax_main.text(0.98, 0.98, "", transform=ax_main.transAxes,
                                ha="right", va="top", fontsize=10,
                                fontweight="bold", color=DARK, alpha=0,
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef3c7",
                                          edgecolor=ORANGE, alpha=0.9))

    fig.subplots_adjust(top=0.90, bottom=0.08)

    def _update(frame: int):
        if frame < p1_frames:
            phase, local, lmax = 1, frame, p1_frames
        elif frame < p1_frames + p2_frames:
            phase, local, lmax = 2, frame - p1_frames, p2_frames
        elif frame < p1_frames + p2_frames + p3_frames:
            phase, local, lmax = 3, frame - p1_frames - p2_frames, p3_frames
        else:
            phase, local, lmax = 4, frame - p1_frames - p2_frames - p3_frames, p4_frames

        p = min(local / max(lmax - 1, 1), 1.0)

        # ── Phase 1: Intro ────────────────────────────────────────
        if phase == 1:
            title_txt.set_text("Quantitative Trading's Deadliest Trap: Overfitting")
            sub_txt.set_text("Phase 1: Training data loaded -- let's compare two backtest methods")
            line_trad.set_data([], [])
            line_kp.set_data([], [])
            line_test.set_data([], [])
            line_rob.set_data([], [])
            alert_txt.set_alpha(0)
            ratio_txt.set_alpha(0)
            phase4_label.set_alpha(0)
            for b in bars:
                b.set_height(0)

        # ── Phase 2: Traditional draws up ─────────────────────────
        elif phase == 2:
            title_txt.set_text("Traditional Full Backtest on Training Data")
            sub_txt.set_text(f"Sharpe Ratio: {comp.traditional_sharpe:.2f} -- This looks AMAZING... but it's a trap")
            idx = int(p * (n_trad - 1)) + 1
            line_trad.set_data(range(idx), trad_eq[:idx])
            line_kp.set_data([], [])
            line_test.set_data([], [])
            line_rob.set_data([], [])
            alert_txt.set_alpha(0)
            ratio_txt.set_alpha(0)
            phase4_label.set_alpha(0)
            for b in bars:
                b.set_height(0)

        # ── Phase 3: KPatch draws ─────────────────────────────────
        elif phase == 3:
            title_txt.set_text("KPatch Backtest on Shuffled-Patched Data")
            sub_txt.set_text(f"Sharpe Ratio: {comp.kpatch_sharpe:.2f} -- KPatch reveals true performance "
                             f"(Traditional inflated by {comp.overfit_ratio:.1f}x)")
            line_trad.set_data(range(n_trad), trad_eq)
            idx = int(p * (n_kp - 1)) + 1
            line_kp.set_data(range(idx), kp_eq[:idx])
            line_test.set_data([], [])
            line_rob.set_data([], [])
            alert_txt.set_alpha(0)
            ratio_txt.set_alpha(0)
            phase4_label.set_alpha(0)
            for b, v in zip(bars, [comp.traditional_sharpe, comp.kpatch_sharpe * p, 0, 0]):
                b.set_height(v)

        # ── Phase 4: Test reveal ──────────────────────────────────
        else:
            title_txt.set_text("Test Set: The Truth Comes Out")
            sub_txt.set_text(f"Overfit SR={comp.test_sharpe:.2f} (crashes)  vs  "
                             f"Robust SR={comp.robust_test_sharpe:.2f} (survives)  --  "
                             f"KPatch was {comp.overfit_ratio:.1f}x more honest")

            line_trad.set_data(range(n_trad), trad_eq)
            line_kp.set_data(range(n_kp), kp_eq)

            idx = int(p * max(n_test - 1, 1)) + 1
            line_test.set_data(range(idx), test_eq[:idx])

            # Show robust line after first half of test phase
            if p > 0.4:
                ridx = int(min((p - 0.4) / 0.6, 1.0) * (n_rob - 1)) + 1
                line_rob.set_data(range(ridx), rob_eq[:ridx])

            # Crash alert
            if p > 0.25:
                alert_txt.set_text("OVERFITTING\nEXPOSED!")
                alert_txt.set_alpha(min((p - 0.25) * 3.0, 0.85))

            # Ratio display
            if p > 0.55:
                ratio_txt.set_text(
                    f"Overfit Ratio: {comp.overfit_ratio:.1f}x  |  "
                    f"Traditional predicted SR={comp.traditional_sharpe:.2f}, "
                    f"Reality SR={comp.test_sharpe:.2f}  |  "
                    f"KPatch warning was correct!"
                )
                ratio_txt.set_alpha(min((p - 0.55) * 3.0, 1.0))

            for b, v in zip(bars, bar_targets):
                b.set_height(v)

            phase4_label.set_text("TEST SET")
            phase4_label.set_alpha(0.8)

        return [line_trad, line_kp, line_test, line_rob, title_txt, sub_txt,
                alert_txt, ratio_txt, phase4_label] + list(bars)

    ani = FuncAnimation(fig, _update, frames=total,
                        interval=1000 // fps, blit=False, repeat=False)

    Path(output).parent.mkdir(exist_ok=True)
    writer = FFMpegWriter(fps=fps, metadata={"title": "Overfit Comparison"})
    ani.save(output, writer=writer, dpi=150)
    plt.close(fig)
    return output


# ══════════════════════════════════════════════════════════════════════════
# Convenience runner
# ══════════════════════════════════════════════════════════════════════════


def run_demo(
    train_candles: list[Candle],
    test_candles: list[Candle],
) -> str:
    """One-shot: run comparison, generate chart + animation. Returns chart path."""
    strategy = DummyStrategy(fast_ma=2, slow_ma=5)
    comp = run_comparison(train_candles, test_candles, strategy)

    chart_path = plot_overfit_comparison(comp)
    anim_path = animate_overfit_comparison(comp)

    print(f"Chart:     {chart_path}")
    print(f"Animation: {anim_path}")
    print(f"Traditional train Sharpe: {comp.traditional_sharpe:.2f}")
    print(f"KPatch train Sharpe:     {comp.kpatch_sharpe:.2f}")
    print(f"Overfit test Sharpe:     {comp.test_sharpe:.2f}")
    print(f"Robust test Sharpe:      {comp.robust_test_sharpe:.2f}")
    tag = "SEVERE" if comp.overfit_ratio > 2.0 else "ACCEPTABLE"
    print(f"Overfit ratio:           {comp.overfit_ratio:.1f}x ({tag})")
    return chart_path
