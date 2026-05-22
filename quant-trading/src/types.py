"""Core type definitions for the quant trading system."""
from dataclasses import dataclass, field
from enum import Enum
import time


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(Enum):
    """订单状态机 — 跟踪订单从创建到终态的全生命周期"""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class ExitReason(Enum):
    """平仓原因 — 每条铁律对应一个退出理由"""
    TAKE_PROFIT = "take_profit"           # 铁律二：价格到达谷底
    STOP_LOSS = "stop_loss"               # 铁律三：自信度跌破阈值
    EMERGENCY_EXIT = "emergency_exit"     # 铁律五：拔网线级偏移
    MANUAL = "manual"
    TIMEOUT = "timeout"                   # 铁律零：超时保护


@dataclass
class Candle:
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Snapshot:
    """Frozen physical state at entry — the one true source for exit decisions."""
    price: float        # P0
    velocity: float     # V (1st derivative)
    acceleration: float # A (2nd derivative)
    timestamp: float


@dataclass
class CubicTrajectory:
    coeffs: tuple       # (a, b, c, d) for ax³+bx²+cx+d
    t0: float
    valley_price: float
    valley_time: float


@dataclass
class Residual:
    raw: float
    smoothed: float
    normalized: float


@dataclass
class Order:
    symbol: str
    side: OrderSide
    type: OrderType
    amount: float
    price: float | None = None


@dataclass
class ExitDecision:
    action: str  # "hold", "take_profit", "stop_loss", "emergency_exit", "timeout"
    confidence: float
    order: Order | None = None
    reason: str = ""


@dataclass
class OrderState:
    """订单状态机 — 跟踪订单生命周期，处理网络断连/部分成交/拒绝/超时

    ⚠️ 避坑6: 每个订单有独立的状态机和重试计数，防止网络断连导致系统崩溃
    """
    order: Order
    status: OrderStatus = OrderStatus.PENDING
    filled_amount: float = 0.0
    retry_count: int = 0
    max_retries: int = 3
    created_at: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)
