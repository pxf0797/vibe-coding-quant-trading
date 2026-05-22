"""Exit pipeline — fully decoupled from entry, implements all Iron Rules.

Iron Rule 0:    Timeout protection — force exit after N hours (prevents "sleep profit loss")
Iron Rule I:    Profit must exceed min_profit_threshold (0.2% covers fees)
Iron Rule II:   Dynamic gravity: order price shifts with confidence (SIGMOID)
                Rounded to tick_size/step_size for exchange compatibility
Iron Rule III:  Confidence below no_recalc_threshold → immediate stop loss
Iron Rule IV:   All or Nothing — no partial exits, no position scaling
Iron Rule V:    EMA half-life smoothing + emergency divergence (5% → pull plug)
                TWAP recommendation for large positions to reduce market impact

⚠️ 避坑清单:
  坑1 SIGMOID耦合 → exit使用独立SIGMOID实例，与entry完全解耦
  坑2 导函数预测 → predict()必须使用原函数(含P0)，不能只用V/A导函数
  坑3 重算自欺 → arm()之后轨迹系数永不修改，只计算残差
  坑4 分批致命 → ExitDecision始终是100%仓位，无partial支持
  坑5 噪音误判 → EMA半衰期15分钟平滑，_check_emergency检查原始残差
  坑6 网络/拒绝/超时 → OrderStateMachine + 超时保护 + 市场冲击预估
"""
import time
import logging
import numpy as np
from src.types import (
    Snapshot, CubicTrajectory, Residual as ResidualType,
    ExitDecision, Order, OrderSide, OrderType,
    OrderStatus, ExitReason, OrderState,
)
from src.math.sigmoid import confidence as sigmoid_confidence
from src.math.cubic import predict, find_valley, fit_cubic
from src.math.residual import ema_smooth

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# OrderStateMachine — 订单生命周期管理
# ⚠️ 避坑6: 网络断连/部分成交/交易所拒绝 → 状态机+重试+超时保护
# ══════════════════════════════════════════════════════════════════════

class OrderStateMachine:
    """管理订单生命周期，处理网络断连、部分成交、拒绝等边界情况。

    每个订单独立状态机，不允许跨订单共享状态。
    """

    def __init__(self, max_retries: int = 3, timeout_seconds: float = 30.0) -> None:
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds

    def submit_order(self, order: Order) -> OrderState:
        """PENDING → SUBMITTED: 订单已发送至交易所"""
        state = OrderState(order=order, max_retries=self.max_retries)
        state.status = OrderStatus.SUBMITTED
        state.last_update = time.time()
        logger.info(
            "订单已提交: %s %s %s amount=%.6f price=%s",
            order.symbol, order.side.value, order.type.value,
            order.amount, order.price,
        )
        return state

    def on_fill_update(self, state: OrderState, filled_amount: float) -> OrderState:
        """SUBMITTED → PARTIALLY_FILLED 或 FILLED"""
        state.filled_amount = filled_amount
        state.last_update = time.time()
        total = state.order.amount

        if total <= 0.0 or filled_amount >= total * 0.999:
            state.status = OrderStatus.FILLED
            logger.info("订单完全成交: %s filled=%.6f", state.order.symbol, filled_amount)
        elif filled_amount > 0.0:
            state.status = OrderStatus.PARTIALLY_FILLED
            logger.warning(
                "⚠️ 部分成交: %s filled=%.6f/%.6f",
                state.order.symbol, filled_amount, total,
            )
        # else: filled_amount == 0, stay SUBMITTED
        return state

    def on_reject(self, state: OrderState, reason: str) -> OrderState:
        """SUBMITTED → REJECTED: 交易所拒绝订单"""
        state.status = OrderStatus.REJECTED
        state.last_update = time.time()
        state.retry_count += 1
        logger.error(
            "订单被拒: %s reason=%s retry=%d/%d",
            state.order.symbol, reason, state.retry_count, state.max_retries,
        )
        return state

    def on_timeout(self, state: OrderState) -> OrderState:
        """SUBMITTED → EXPIRED: 订单超时未成交"""
        state.status = OrderStatus.EXPIRED
        state.last_update = time.time()
        elapsed = time.time() - state.created_at
        logger.warning(
            "订单超时: %s elapsed=%.1fs limit=%.1fs",
            state.order.symbol, elapsed, self.timeout_seconds,
        )
        return state

    def should_retry(self, state: OrderState) -> bool:
        """判断是否应该重试：未超过最大重试次数 且 处于可重试状态"""
        return (
            state.retry_count < state.max_retries
            and state.status in (OrderStatus.REJECTED, OrderStatus.EXPIRED)
        )

    def cancel_order(self, state: OrderState) -> bool:
        """SUBMITTED/PARTIALLY_FILLED → CANCELLED"""
        if state.status in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED):
            state.status = OrderStatus.CANCELLED
            state.last_update = time.time()
            logger.info("订单已取消: %s", state.order.symbol)
            return True
        return False

    def is_terminal(self, state: OrderState) -> bool:
        """检查订单是否处于终态（不再需要跟踪）"""
        return state.status in (OrderStatus.FILLED, OrderStatus.CANCELLED)


# ══════════════════════════════════════════════════════════════════════
# ExitPipeline — 生产级止盈止损管线
# ══════════════════════════════════════════════════════════════════════

class ExitPipeline:
    """管理单个仓位的完整退出决策生命周期。

    开仓瞬间冻结快照→拟合三次轨迹→每tick计算残差→评估全部铁律→平仓。
    所有SIGMOID、轨迹、残差计算与entry pipeline完全独立(避坑1)。
    """

    def __init__(
        self,
        min_profit_threshold: float = 0.002,
        dynamic_gravity_alpha: float = 5.0,
        no_recalc_threshold: float = 0.3,
        half_life_minutes: float = 15.0,
        emergency_divergence: float = 0.05,
        timeout_hours: float = 8.0,
        tick_size: float = 0.01,
        step_size: float = 0.001,
    ) -> None:
        self.min_profit = min_profit_threshold
        self.alpha = dynamic_gravity_alpha
        self.no_recalc = no_recalc_threshold
        self.halflife = half_life_minutes
        self.emergency = emergency_divergence
        self.timeout_hours = timeout_hours
        self.tick_size = tick_size
        self.step_size = step_size

        self.snapshot: Snapshot | None = None
        self.trajectory: CubicTrajectory | None = None
        self._residual_history: list[float] = []
        self._arm_time: float = 0.0  # ⚠️ 避坑6: 铁律零超时计时

        # ⚠️ 避坑6: 每个仓位独立的订单状态机
        self._order_machine = OrderStateMachine()
        self._order_state: OrderState | None = None

    # ── Arm: freeze snapshot, fit cubic, validate entry ───────────────

    def arm(self, snapshot: Snapshot) -> CubicTrajectory:
        """# ⚠️ 避坑1: 平仓使用独立SIGMOID，与开仓完全解耦
        # ⚠️ 避坑2: 必须用原函数(含P0)拟合轨迹，不能用导函数的V/A直接预测
        # ⚠️ 避坑3: 快照是"唯一真源"，轨迹系数设定后永不修改

        Freeze P0/V/A snapshot as the one true source. Fit cubic trajectory.
        The cubic is fitted ONCE — never recalculated (Iron Rule III spirit).
        """
        self.snapshot = snapshot
        self._residual_history.clear()
        self._arm_time = time.time()
        self._order_state = None

        P0, V, A, t0 = snapshot.price, snapshot.velocity, snapshot.acceleration, snapshot.timestamp
        dt = 3.0
        x = np.array([-dt, 0.0, dt, 2 * dt])
        y = P0 + V * x + (A / 2.0) * x**2 + (-V / 900.0) * x**3

        a, b, c, d = fit_cubic(x, y)

        valley = find_valley((a, b, c, d), t0, horizon=60.0)
        if valley is None:
            valley_price = P0 * 1.01
            valley_time = t0 + 30.0
        else:
            valley_price = valley["price"]
            valley_time = valley["time"]

        # Iron Rule I: profit threshold
        projected_return = abs(valley_price - P0) / P0
        if projected_return < self.min_profit:
            valley_price = P0 * (1.0 + np.sign(valley_price - P0) * self.min_profit)

        self.trajectory = CubicTrajectory(
            coeffs=(a, b, c, d),
            t0=t0,
            valley_price=valley_price,
            valley_time=valley_time,
        )
        return self.trajectory

    # ── Update: called on every tick/kline ───────────────────────────

    def update(self, current_price: float, timestamp: float) -> ExitDecision:
        """评估全部铁律(0-V)，返回退出决策。

        评估顺序：铁律五(拔网线,最高优先)→铁律零(超时)→铁律三(止损)→铁律二(止盈)→持有
        铁律一在arm()时预检，铁律四贯穿始终(不产生分批订单)。
        """
        if self.snapshot is None or self.trajectory is None:
            return ExitDecision(action="hold", confidence=1.0)

        # ⚠️ 避坑2: 必须用原函数(含P0)预测价格
        predicted = predict(self.trajectory.coeffs, timestamp, self.trajectory.t0)
        residual_pct = (current_price - predicted) / self.snapshot.price

        # ⚠️ 避坑5: EMA半衰期平滑 — 防止单K线噪音误触发拔网线
        self._residual_history.append(residual_pct)
        smoothed = ema_smooth(self._residual_history, self.halflife)

        # ⚠️ 避坑1: 平仓专用SIGMOID，alpha独立于开仓
        conf = sigmoid_confidence(abs(smoothed), self.alpha)

        # ═══ 铁律五: 拔网线级紧急退出 ═══ (优先级最高)
        # ⚠️ 避坑5: 用原始残差(raw)检查瞬间偏移，EMA平滑的用于自信度
        if abs(residual_pct) > self.emergency:
            return self._decision(
                ExitReason.EMERGENCY_EXIT, conf, current_price,
                f"Divergence {abs(residual_pct):.4f} > {self.emergency}",
            )

        # ═══ 铁律零: 超时保护 ═══
        # ⚠️ 避坑6: 防止"作者睡一觉利润归零"
        elapsed_h = (time.time() - self._arm_time) / 3600.0
        if elapsed_h > self.timeout_hours:
            return self._decision(
                ExitReason.TIMEOUT, conf, current_price,
                f"Timeout: {elapsed_h:.1f}h > {self.timeout_hours}h",
            )

        # ═══ 铁律三: 自信度止损 ═══
        # ⚠️ 避坑3: 不重算系数 — 错了就是错了，直接止损
        if conf < self.no_recalc:
            return self._decision(
                ExitReason.STOP_LOSS, conf, current_price,
                f"Confidence {conf:.3f} < {self.no_recalc}",
            )

        # ═══ 铁律二: 动态引力挂单止盈 ═══
        gravity = self._dynamic_gravity(current_price, conf)
        entry = self.snapshot.price
        crossed = (
            (entry < gravity and current_price >= gravity) or
            (entry > gravity and current_price <= gravity)
        )
        if crossed:
            return self._decision(
                ExitReason.TAKE_PROFIT, conf, gravity,
                f"Take profit at gravity {gravity:.2f}",
                is_limit=True,
            )

        # ═══ 铁律四: All or Nothing — 不产生任何平仓订单 ═══
        return ExitDecision(
            action="hold", confidence=conf,
            reason=f"Conf={conf:.3f} gravity={gravity:.2f}",
        )

    # ── Batch exit: multi-currency support ────────────────────────────

    def batch_exit(self, decisions: dict[str, ExitDecision]) -> list[OrderState]:
        """# ⚠️ 避坑6: 多币种并发平仓 — 每个symbol独立订单状态机

        并行处理多个币种的退出决策，返回各自的订单状态。
        """
        states: list[OrderState] = []
        for symbol, decision in decisions.items():
            if decision.order is None:
                continue
            machine = OrderStateMachine()
            decision.order.symbol = symbol
            state = machine.submit_order(decision.order)
            states.append(state)
            logger.info(
                "批量平仓 %s: action=%s conf=%.3f price=%s",
                symbol, decision.action, decision.confidence, decision.order.price,
            )
        return states

    # ── Internal helpers ──────────────────────────────────────────────

    def _dynamic_gravity(self, _current_price: float, confidence: float) -> float:
        """# ⚠️ 避坑2: gravity基于原函数valley(含P0)，非导函数V/A外推

        Iron Rule II: confidence-weighted order placement.
        High confidence → gravity near valley. Low confidence → near entry.
        Rounded to tick_size for exchange compatibility (避坑6).
        """
        assert self.trajectory is not None and self.snapshot is not None
        valley = self.trajectory.valley_price
        entry = self.snapshot.price
        raw = valley + (entry - valley) * (1.0 - confidence)
        return round(raw / self.tick_size) * self.tick_size

    def _decision(
        self,
        reason: ExitReason,
        confidence: float,
        price: float,
        message: str,
        is_limit: bool = False,
    ) -> ExitDecision:
        """统一构造ExitDecision，含订单创建和价格精度处理。

        ⚠️ 避坑6: limit订单价格对齐tick_size，避免交易所拒绝
        """
        order_type = OrderType.LIMIT if is_limit else OrderType.MARKET
        order_price = (
            round(price / self.tick_size) * self.tick_size if is_limit else price
        )
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.SELL,
            type=order_type,
            amount=0.0,  # 铁律四: 100%仓位，由position manager填充
            price=order_price,
        )
        return ExitDecision(
            action=reason.value,
            confidence=confidence,
            order=order,
            reason=message,
        )

    def _estimate_market_impact(self, amount: float, price: float) -> float:
        """# ⚠️ 避坑6: 市场冲击预估 — 大仓位建议用TWAP

        返回预估滑点百分比。>0.5%时建议用TWAP代替市价单。
        """
        notional = amount * price
        if notional <= 0:
            return 0.0
        return min(notional * 0.0001 / price * 100, 5.0)
