"""CCXT exchange gateway — order execution and position sync (~80 lines).

WebSocket streaming is stubbed; real-time feed via polling for simplicity.
"""
import ccxt
from loguru import logger
from src.types import Order, OrderSide, OrderType


class ExchangeGateway:
    """Thin wrapper around CCXT for order placement and balance queries."""

    def __init__(self, exchange_id: str = "binance", testnet: bool = True):
        exchange_class = getattr(ccxt, exchange_id)
        self._ex: ccxt.Exchange = exchange_class({
            "apiKey": "",
            "secret": "",
            "options": {"defaultType": "spot"},
        })
        if testnet:
            self._ex.set_sandbox_mode(True)

    def fetch_ticker(self, symbol: str = "BTC/USDT") -> dict:
        """Get current ticker price."""
        return self._ex.fetch_ticker(symbol)

    def fetch_balance(self, currency: str = "USDT") -> float:
        """Get free balance for a currency."""
        balance = self._ex.fetch_balance()
        return float(balance.get(currency, {}).get("free", 0.0))

    def place_order(self, order: Order) -> dict | None:
        """Submit order to exchange. Returns exchange response or None on error."""
        try:
            result = self._ex.create_order(
                symbol=order.symbol,
                type=order.type.value,
                side=order.side.value,
                amount=order.amount,
                price=order.price,
            )
            logger.info(f"Order placed: {result['id']} {order.side.value} {order.amount}")
            return result
        except ccxt.InsufficientFunds:
            logger.error("Insufficient funds for order")
            return None
        except Exception as e:
            logger.error(f"Order failed: {e}")
            return None

    def cancel_all_orders(self, symbol: str = "BTC/USDT") -> None:
        """Cancel all open orders for a symbol."""
        try:
            self._ex.cancel_all_orders(symbol)
        except Exception as e:
            logger.warning(f"Cancel orders failed: {e}")

    # ─── WebSocket stub (polling fallback) ───

    def stream_ticker(self, symbol: str = "BTC/USDT", interval: float = 1.0):
        """Generator: yields ticker dicts at interval. Stub for WebSocket."""
        import time
        while True:
            try:
                yield self.fetch_ticker(symbol)
            except Exception as e:
                logger.warning(f"Ticker fetch error: {e}")
            time.sleep(interval)
