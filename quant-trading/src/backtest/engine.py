"""Simplified event-driven backtesting engine (~100 lines)."""
from dataclasses import dataclass, field
from src.types import Candle, Order, OrderSide
from src.strategy.base import Strategy


@dataclass
class BacktestResult:
    total_return: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    trades: list[dict] = field(default_factory=list)


class BacktestEngine:
    """Minimal event-driven backtester. Feeds candles to strategy, tracks PnL."""

    def __init__(self, initial_capital: float = 10_000.0):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position: float = 0.0    # units held
        self.entry_price: float = 0.0
        self.trades: list[dict] = []

    def run(self, candles: list[Candle], strategy: Strategy) -> BacktestResult:
        """Feed candles sequentially to strategy, simulate fills."""
        peak = self.capital
        max_dd = 0.0

        for i, c in enumerate(candles):
            # Mark-to-market: current position value
            if self.position > 0:
                equity = self.capital + self.position * c.close
                peak = max(peak, equity)
                dd = (peak - equity) / peak if peak > 0 else 0.0
                max_dd = max(max_dd, dd)

            # Get strategy orders
            orders = strategy.on_candle(c)
            for o in orders:
                self._execute(o, c, i)

        # Close any remaining position at last price
        if self.position > 0 and candles:
            self.capital += self.position * candles[-1].close
            self.position = 0.0

        total_return = (self.capital - self.initial_capital) / self.initial_capital
        wins = sum(1 for t in self.trades if t.get("pnl", 0) > 0)
        win_rate = wins / len(self.trades) if self.trades else 0.0

        return BacktestResult(
            total_return=total_return,
            max_drawdown=max_dd,
            win_rate=win_rate,
            trades=self.trades,
        )

    def _execute(self, order: Order, candle: Candle, idx: int) -> None:
        fill_price = candle.close  # simplified: fill at close

        if order.side == OrderSide.BUY:
            cost = order.amount * fill_price
            if cost <= self.capital:
                self.capital -= cost
                self.position += order.amount
                self.entry_price = fill_price
                self.trades.append({
                    "idx": idx, "side": "buy", "price": fill_price,
                    "amount": order.amount, "pnl": 0.0,
                })

        elif order.side == OrderSide.SELL and self.position > 0:
            pnl = self.position * (fill_price - self.entry_price)
            self.capital += self.position * fill_price
            self.trades.append({
                "idx": idx, "side": "sell", "price": fill_price,
                "amount": self.position, "pnl": pnl,
            })
            self.position = 0.0
