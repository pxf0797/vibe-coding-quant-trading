"""Demo: Entry → Snapshot → Cubic → Residual → Exit. Outputs text + PNG charts."""
import numpy as np
from src.types import Snapshot, Candle, Order, OrderSide, OrderType
from src.strategy.entry import EntryPipeline
from src.strategy.exit import ExitPipeline, OrderStateMachine
from src.config import load_config
from src.visualize import plot_scenario, plot_summary_dashboard


def _header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _run_scenario(name: str, make_candles, cfg_override=None) -> dict:
    """Run one scenario, return plot data + print results."""
    cfg = load_config()
    if cfg_override:
        for k, v in cfg_override.items():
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

    candles = make_candles()

    # ── scan for entry ──
    armed, entry_idx = False, -1
    for i, c in enumerate(candles):
        if not armed and entry.should_enter(c):
            snap = entry.take_snapshot(c)
            traj = exit_pipe.arm(snap)
            armed, entry_idx = True, i
            print(f"[入场] idx={i} P₀={snap.price:.2f} V={snap.velocity:.4f}")
            print(f"  谷底目标: {traj.valley_price:.2f}  预期回报: {abs(traj.valley_price - snap.price) / snap.price:.3%}")
            break

    if not armed:
        c = candles[len(candles) // 3]
        snap = entry.take_snapshot(c)
        traj = exit_pipe.arm(snap)
        armed, entry_idx = True, len(candles) // 3
        print(f"[强制造入场] idx={entry_idx} P₀={snap.price:.2f}")

    sn = exit_pipe.snapshot
    tr = exit_pipe.trajectory
    valley = tr.valley_price if tr else sn.price

    # ── tick ──
    actuals, predicted_vals, residuals, confidences = [], [], [], []
    exit_tick, exit_action = None, "hold"

    print(f"\n{'idx':>5s} {'价格':>8s} {'预测':>8s}  {'残差%':>7s} {'自信度':>7s} {'决策':>12s}")
    print("-" * 55)

    for i in range(entry_idx + 1, len(candles)):
        c = candles[i]
        decision = exit_pipe.update(c.close, c.timestamp)
        pred = exit_pipe.trajectory
        priced = (
            pred.coeffs[0] * (c.timestamp - pred.t0) ** 3
            + pred.coeffs[1] * (c.timestamp - pred.t0) ** 2
            + pred.coeffs[2] * (c.timestamp - pred.t0)
            + pred.coeffs[3]
        ) if pred else c.close
        r_pct = (c.close - priced) / sn.price * 100

        actuals.append(c.close)
        predicted_vals.append(priced)
        residuals.append(r_pct)
        confidences.append(decision.confidence)

        print(f"{i:>5d} {c.close:>8.2f} {priced:>8.2f} {r_pct:>+7.3f} {decision.confidence:>7.3f} {decision.action:>12s}")

        if decision.action != "hold":
            exit_tick = i - entry_idx - 1  # index within collected arrays
            exit_action = decision.action
            print(f"\n  >>> 平仓: {decision.action} — {decision.reason}")
            break
    else:
        print(f"  (未触发平仓，共{len(candles) - entry_idx - 1}根K线)")

    if exit_tick is None and actuals:
        exit_tick = len(actuals) - 1
        exit_action = "(untriggered)"

    # times relative to entry
    times = list(range(len(actuals)))

    return {
        "name": name,
        "times": times,
        "actuals": actuals,
        "predicted": predicted_vals,
        "snapshot_price": sn.price,
        "valley_price": valley,
        "residuals": residuals,
        "confidences": confidences,
        "exit_idx": exit_tick,
        "exit_action": exit_action,
        "no_recalc_threshold": cfg.exit.no_recalc_threshold,
        "emergency_divergence": cfg.exit.emergency_divergence,
    }


def demo_scenario_1_normal() -> dict:
    _header("场景1: 正常止盈 — 铁律二动态引力挂单")

    def make():
        np.random.seed(42)
        n = 80
        base = 100.0
        trend = np.linspace(0, -5, n)
        noise = np.random.randn(n) * 0.2
        prices = base + trend + noise
        prices[-25:] = base - 4.5 + np.linspace(0, -0.5, 25) + np.random.randn(25) * 0.1
        return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1, close=p, volume=10.0)
                for i, p in enumerate(prices)]

    return _run_scenario("1-Normal Take Profit", make)


def demo_scenario_2_divergence() -> dict:
    _header("场景2: 偏离止损 — 铁律三自信度跌破阈值")

    def make():
        np.random.seed(99)
        base = 100.0
        n = 60
        trend = np.linspace(0, -2, n)
        noise = np.random.randn(n) * 0.15
        prices = base + trend + noise
        # sharp reversal after entry
        prices[-20:] = base - 1.5 + np.linspace(0, 6.0, 20) + np.random.randn(20) * 0.2
        return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1, close=p, volume=10.0)
                for i, p in enumerate(prices)]

    return _run_scenario("2-Stop Loss (Divergence)", make)


def demo_scenario_3_emergency() -> dict:
    _header("场景3: 极端行情 — 铁律五拔网线 (emergency)")

    def make():
        np.random.seed(7)
        base = 100.0
        n = 60
        trend = np.linspace(0, -0.5, n)
        noise = np.random.randn(n) * 0.1
        prices = base + trend + noise
        # insert 8% spike at idx 35
        prices[35] = base + 8.0
        return [Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1, close=p, volume=10.0)
                for i, p in enumerate(prices)]

    return _run_scenario("3-Emergency Exit", make, {"emergency_divergence": 0.05})


def demo_scenario_4_order_state_machine() -> None:
    _header("场景4: 订单状态机生命周期")

    machine = OrderStateMachine(max_retries=3, timeout_seconds=5.0)
    order = Order(symbol="BTC/USDT", side=OrderSide.SELL, type=OrderType.LIMIT, amount=0.01, price=97000.0)
    st = machine.submit_order(order)
    print(f"  提交 → {st.status.value}")
    st = machine.on_fill_update(st, 0.005)
    print(f"  部分成交(50%) → {st.status.value} filled={st.filled_amount}")
    st = machine.on_fill_update(st, 0.01)
    print(f"  完全成交 → {st.status.value} terminal={machine.is_terminal(st)}")

    # Reject + retry
    o2 = Order(symbol="ETH/USDT", side=OrderSide.SELL, type=OrderType.MARKET, amount=0.1, price=3200.0)
    s2 = machine.submit_order(o2)
    for i in range(3):
        s2 = machine.on_reject(s2, "rate limit" if i else "insufficient margin")
        print(f"  被拒({i+1}/3) → {s2.status.value} retry={s2.retry_count} should_retry={machine.should_retry(s2)}")

    # Cancel
    o3 = Order(symbol="SOL/USDT", side=OrderSide.SELL, type=OrderType.LIMIT, amount=1.0, price=150.0)
    s3 = machine.submit_order(o3)
    print(f"  取消 → ok={machine.cancel_order(s3)} status={s3.status.value}")

    # Timeout
    o4 = Order(symbol="DOGE/USDT", side=OrderSide.SELL, type=OrderType.LIMIT, amount=1000.0, price=0.35)
    s4 = machine.submit_order(o4)
    s4 = machine.on_timeout(s4)
    print(f"  超时 → {s4.status.value} terminal={machine.is_terminal(s4)}")


def main() -> None:
    print("=" * 60)
    print("  Vibe Coding 量化交易 — 生产级平仓管线演示")
    print("=" * 60)

    s1 = demo_scenario_1_normal()
    s2 = demo_scenario_2_divergence()
    s3 = demo_scenario_3_emergency()
    demo_scenario_4_order_state_machine()

    # ── generate charts ──
    print(f"\n{'='*60}")
    print("  生成图表...")

    scenarios = [s1, s2, s3]
    for sc in scenarios:
        path = plot_scenario(
            filename=f"{sc['name'].replace(' ', '_').replace('-','')}.png",
            title=sc["name"],
            times=sc["times"],
            actuals=sc["actuals"],
            predicted=sc["predicted"],
            snapshot_price=sc["snapshot_price"],
            valley_price=sc["valley_price"],
            residuals=sc["residuals"],
            confidences=sc["confidences"],
            exit_idx=sc["exit_idx"],
            exit_action=sc["exit_action"],
            no_recalc_threshold=sc["no_recalc_threshold"],
            emergency_divergence=sc["emergency_divergence"],
        )
        print(f"  ✓ {path}")

    dash = plot_summary_dashboard(scenarios)
    print(f"  ✓ {dash}")

    print(f"\n  图表保存在 quant-trading/charts/")

    # ── 动态可视化 ──
    print(f"\n{'='*60}")
    print("  动态可视化...")
    try:
        from src.datarecorder import ScenarioRunner
        from src.visualize_animate import create_animation
        from src.visualize_plotly import create_interactive

        runner = ScenarioRunner()
        for result in runner.run_all():
            mp4 = create_animation(result)
            html = create_interactive(result)
            print(f"  {result.name}: {mp4} | {html}")
    except ImportError as e:
        print(f"  [动态可视化跳过: {e}]")

    # ── 新增场景 ──
    try:
        from src.datarecorder import ScenarioRunner
        from src.visualize_animate import create_animation
        from src.visualize_plotly import create_interactive

        runner = ScenarioRunner()
        s5 = runner.run_scenario_5_head_shoulders()
        s6_train, s6_test = runner.run_scenario_6_overfit_trap()
        s7_multi = runner.run_scenario_7_multi_coin()
        for s in [s5, s6_train, s6_test, *s7_multi]:
            if hasattr(s, 'records') and s.records:
                mp4 = create_animation(s)
                html = create_interactive(s)
                print(f"  📊 {s.name}: {mp4} | {html}")
    except Exception as e:
        print(f"  [新场景跳过: {e}]")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
