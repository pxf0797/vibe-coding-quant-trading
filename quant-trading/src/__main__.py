"""Demo: Entry → Freeze Snapshot → Cubic Trajectory → Residual → Exit Decision.

演示场景：
  1. 正常运行 → 铁律二动态引力挂单 → 止盈
  2. 偏移场景 → 铁律三自信度止损
  3. 极端场景 → 铁律五拔网线
  4. 订单状态机生命周期展示
"""
import numpy as np
from src.types import Snapshot, Candle, Order, OrderSide, OrderType
from src.strategy.entry import EntryPipeline
from src.strategy.exit import ExitPipeline, OrderStateMachine
from src.config import load_config


def _header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def demo_scenario_1_normal() -> None:
    """场景1: 正常运行 → 铁律二动态引力挂单 → 止盈"""
    _header("场景1: 正常止盈 — 铁律二动态引力挂单")

    cfg = load_config()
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

    np.random.seed(42)
    n = 200
    base = 100.0
    trend = np.linspace(0, -5, n)
    noise = np.random.randn(n) * 0.2
    prices = base + trend + noise
    # Price continues along predicted trajectory (tight to cubic)
    prices[-30:] = base - 4.5 + np.linspace(0, -0.5, 30) + np.random.randn(30) * 0.1

    candles = [
        Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1, close=p, volume=10.0)
        for i, p in enumerate(prices)
    ]

    armed = False
    entry_idx = -1
    for i, c in enumerate(candles):
        if not armed and entry.should_enter(c):
            snap = entry.take_snapshot(c)
            traj = exit_pipe.arm(snap)
            armed = True
            entry_idx = i
            print(f"[入场] idx={i} P0={snap.price:.2f} V={snap.velocity:.4f} A={snap.acceleration:.4f}")
            print(f"  谷底: price={traj.valley_price:.2f} time={traj.valley_time:.1f}")
            print(f"  铁律一: 预期回报={abs(traj.valley_price - snap.price) / snap.price:.3%}")
            print(f"\n{'idx':>6s} {'价格':>8s} {'预测':>8s} {'残差%':>8s} {'自信度':>8s} {'决策':>12s}")
            print("-" * 58)

    if not armed:
        print("  [跳过] 无入场信号")
        return

    for i in range(entry_idx + 1, min(entry_idx + 40, len(candles))):
        c = candles[i]
        decision = exit_pipe.update(c.close, c.timestamp)
        pred = exit_pipe.trajectory
        if pred:
            predicted = (
                pred.coeffs[0] * (c.timestamp - pred.t0) ** 3
                + pred.coeffs[1] * (c.timestamp - pred.t0) ** 2
                + pred.coeffs[2] * (c.timestamp - pred.t0)
                + pred.coeffs[3]
            )
        else:
            predicted = c.close
        residual_pct = (c.close - predicted) / exit_pipe.snapshot.price * 100 if exit_pipe.snapshot else 0.0

        print(
            f"{i:>6d} {c.close:>8.2f} {predicted:>8.2f} {residual_pct:>8.3f} "
            f"{decision.confidence:>8.3f} {decision.action:>12s}"
        )
        if decision.action != "hold":
            print(f"\n  >>> 平仓触发: {decision.action} — {decision.reason}")
            break
    else:
        print("  (30根K线内未触发平仓)")


def demo_scenario_2_divergence() -> None:
    """场景2: 价格偏移 → 铁律三自信度跌破阈值 → 止损"""
    _header("场景2: 偏离止损 — 铁律三自信度跌破阈值")

    cfg = load_config()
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

    np.random.seed(99)
    n = 80
    base = 100.0
    trend = np.linspace(0, -2, n)
    noise = np.random.randn(n) * 0.15
    prices = base + trend + noise
    # After entry, price reverses sharply away from prediction
    prices[-25:] = base - 1.5 + np.linspace(0, 4.0, 25) + np.random.randn(25) * 0.2

    candles = [
        Candle(timestamp=float(i), open=p, high=p + 0.1, low=p - 0.1, close=p, volume=10.0)
        for i, p in enumerate(prices)
    ]

    armed = False
    entry_idx = -1
    for i, c in enumerate(candles):
        if not armed and entry.should_enter(c):
            snap = entry.take_snapshot(c)
            exit_pipe.arm(snap)
            armed = True
            entry_idx = i
            print(f"[入场] idx={i} P0={snap.price:.2f} V={snap.velocity:.4f}")
            print(f"\n{'idx':>6s} {'价格':>8s} {'预测':>8s} {'残差%':>8s} {'自信度':>8s} {'决策':>12s}")
            print("-" * 58)

    if not armed:
        print("  [跳过] 无入场信号")
        return

    for i in range(entry_idx + 1, min(entry_idx + 30, len(candles))):
        c = candles[i]
        decision = exit_pipe.update(c.close, c.timestamp)
        pred = exit_pipe.trajectory
        predicted = (
            pred.coeffs[0] * (c.timestamp - pred.t0) ** 3
            + pred.coeffs[1] * (c.timestamp - pred.t0) ** 2
            + pred.coeffs[2] * (c.timestamp - pred.t0)
            + pred.coeffs[3]
        ) if pred else c.close
        residual_pct = (c.close - predicted) / exit_pipe.snapshot.price * 100 if exit_pipe.snapshot else 0.0

        print(
            f"{i:>6d} {c.close:>8.2f} {predicted:>8.2f} {residual_pct:>8.3f} "
            f"{decision.confidence:>8.3f} {decision.action:>12s}"
        )
        if decision.action != "hold":
            print(f"\n  >>> 平仓触发: {decision.action} — {decision.reason}")
            break
    else:
        print("  (30根K线内未触发平仓)")


def demo_scenario_3_emergency() -> None:
    """场景3: 极端行情 → 铁律五拔网线"""
    _header("场景3: 极端行情 — 铁律五拔网线(emergency_exit)")

    cfg = load_config()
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

    np.random.seed(7)
    n = 80
    base = 100.0
    trend = np.linspace(0, -1, n)
    noise = np.random.randn(n) * 0.1
    prices = base + trend + noise
    entry_idx = 30

    # Create a sharp 8% spike — way beyond emergency_divergence (5%)
    spike_idx = entry_idx + 5
    spike_start = entry_idx + 4
    # Normal prices until spíke
    candles = []
    for i in range(n):
        p = base + trend[i] + noise[i] if i < n else base
        if i == spike_idx:
            p = base - 0.5 + 8.5  # +8% spike
        elif i > spike_idx:
            p = base - 0.5 + 8.5 + np.random.randn() * 0.3
        candles.append(Candle(
            timestamp=float(i), open=p, high=p + 0.1,
            low=p - 0.1, close=p, volume=10.0,
        ))

    armed = False
    for i in range(entry_idx):
        c = candles[i]
        if not armed and entry.should_enter(c):
            snap = entry.take_snapshot(c)
            exit_pipe.arm(snap)
            armed = True
            entry_idx_actual = i
            print(f"[入场] idx={i} P0={snap.price:.2f} V={snap.velocity:.4f}")
            print(f"\n{'idx':>6s} {'价格':>8s} {'预测':>8s} {'残差%':>8s} {'自信度':>8s} {'决策':>12s}")
            print("-" * 58)

    if not armed:
        # Force an entry at idx 25 for demo purposes
        c = candles[25]
        snap = entry.take_snapshot(c)
        exit_pipe.arm(snap)
        armed = True
        entry_idx_actual = 25
        print(f"[入场] idx=25 P0={snap.price:.2f} V={snap.velocity:.4f}")
        print(f"\n{'idx':>6s} {'价格':>8s} {'预测':>8s} {'残差%':>8s} {'自信度':>8s} {'决策':>12s}")
        print("-" * 58)

    if not armed:
        print("  [跳过] 无入场信号")
        return

    for i in range(entry_idx_actual + 1, len(candles)):
        c = candles[i]
        decision = exit_pipe.update(c.close, c.timestamp)
        pred = exit_pipe.trajectory
        predicted = (
            pred.coeffs[0] * (c.timestamp - pred.t0) ** 3
            + pred.coeffs[1] * (c.timestamp - pred.t0) ** 2
            + pred.coeffs[2] * (c.timestamp - pred.t0)
            + pred.coeffs[3]
        ) if pred else c.close
        residual_pct = (c.close - predicted) / exit_pipe.snapshot.price * 100 if exit_pipe.snapshot else 0.0

        print(
            f"{i:>6d} {c.close:>8.2f} {predicted:>8.2f} {residual_pct:>8.3f} "
            f"{decision.confidence:>8.3f} {decision.action:>12s}"
        )
        if decision.action != "hold":
            print(f"\n  >>> 平仓触发: {decision.action} — {decision.reason}")
            break


def demo_scenario_4_order_state_machine() -> None:
    """场景4: 订单状态机生命周期展示"""
    _header("场景4: 订单状态机生命周期")

    machine = OrderStateMachine(max_retries=3, timeout_seconds=5.0)

    order = Order(
        symbol="BTC/USDT", side=OrderSide.SELL,
        type=OrderType.LIMIT, amount=0.01, price=97000.0,
    )
    print(f"创建订单: {order.symbol} {order.side.value} {order.type.value} "
          f"amount={order.amount} @ {order.price}")

    # 1. Submit
    state = machine.submit_order(order)
    print(f"  1. 提交 → {state.status.value}")

    # 2. Partial fill
    state = machine.on_fill_update(state, 0.005)
    print(f"  2. 部分成交(50%) → {state.status.value} filled={state.filled_amount}")

    # 3. Full fill
    state = machine.on_fill_update(state, 0.01)
    print(f"  3. 完全成交 → {state.status.value} terminal={machine.is_terminal(state)}")

    # 4. Simulate reject + retry
    order2 = Order(
        symbol="ETH/USDT", side=OrderSide.SELL,
        type=OrderType.MARKET, amount=0.1, price=3200.0,
    )
    state2 = machine.submit_order(order2)
    print(f"\n  新订单: {order2.symbol}")
    print(f"  提交 → {state2.status.value}")

    state2 = machine.on_reject(state2, "insufficient margin")
    print(f"  被拒(insufficient margin) → {state2.status.value} retry={state2.retry_count}")
    print(f"  应重试? {machine.should_retry(state2)}")

    # Retry twice more → exceed max
    state2 = machine.on_reject(state2, "rate limit")
    state2 = machine.on_reject(state2, "rate limit")
    print(f"  第3次被拒 → {state2.status.value} retry={state2.retry_count}/{state2.max_retries}")
    print(f"  应重试? {machine.should_retry(state2)} (超过max_retries)")

    # 5. Cancel
    order3 = Order(
        symbol="SOL/USDT", side=OrderSide.SELL,
        type=OrderType.LIMIT, amount=1.0, price=150.0,
    )
    state3 = machine.submit_order(order3)
    cancelled = machine.cancel_order(state3)
    print(f"\n  订单 {order3.symbol}: 提交→取消={cancelled} status={state3.status.value}")
    print(f"  再取消(幂等)={machine.cancel_order(state3)}")

    # 6. Timeout scenario
    order4 = Order(
        symbol="DOGE/USDT", side=OrderSide.SELL,
        type=OrderType.LIMIT, amount=1000.0, price=0.35,
    )
    state4 = machine.submit_order(order4)
    state4 = machine.on_timeout(state4)
    print(f"\n  订单 {order4.symbol}: 超时→{state4.status.value} "
          f"terminal={machine.is_terminal(state4)} should_retry={machine.should_retry(state4)}")


def main() -> None:
    print("=" * 60)
    print("  Vibe Coding 量化交易 — 生产级平仓管线演示")
    print("=" * 60)

    demo_scenario_1_normal()
    demo_scenario_2_divergence()
    demo_scenario_3_emergency()
    demo_scenario_4_order_state_machine()

    print(f"\n{'='*60}")
    print("  全部演示完成")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
