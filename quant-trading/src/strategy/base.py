"""Strategy base class — callback-driven interface."""
from abc import ABC, abstractmethod
from src.types import Candle, Order


class Strategy(ABC):
    """Every strategy receives candles and order fills via callbacks."""

    name: str = "base"

    @abstractmethod
    def on_candle(self, candle: Candle) -> list[Order]:
        """Called on each new kline. Return list of orders to execute."""
        ...

    def on_order_filled(self, order: Order) -> None:
        """Called when a submitted order is filled. Override if needed."""
        pass
