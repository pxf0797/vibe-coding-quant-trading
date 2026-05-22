"""CCXT data fetcher with CSV caching."""
import csv
from pathlib import Path

import ccxt
import pandas as pd
from loguru import logger

from src.types import Candle


CACHE_DIR = Path(__file__).parent.parent.parent / "data_cache"


class DataFetcher:
    """Fetch OHLCV from exchange, cache locally as CSV."""

    def __init__(self, exchange_id: str = "binance", testnet: bool = True):
        exchange_class = getattr(ccxt, exchange_id)
        self._exchange = exchange_class({"options": {"defaultType": "spot"}})
        if testnet:
            self._exchange.set_sandbox_mode(True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_ohlcv(
        self, symbol: str = "BTC/USDT", timeframe: str = "1m", limit: int = 500
    ) -> list[Candle]:
        """Fetch OHLCV candles from exchange. Falls back to cache."""
        cache_path = CACHE_DIR / f"{symbol.replace('/', '_')}_{timeframe}.csv"

        try:
            raw = self._exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            candles = [
                Candle(
                    timestamp=row[0] / 1000.0,
                    open=row[1],
                    high=row[2],
                    low=row[3],
                    close=row[4],
                    volume=row[5],
                )
                for row in raw
            ]
            self._save_cache(candles, cache_path)
            logger.info(f"Fetched {len(candles)} {symbol} {timeframe} candles")
            return candles
        except Exception:
            logger.warning(f"Fetch failed, trying cache: {cache_path}")
            return self._load_cache(cache_path)

    def _save_cache(self, candles: list[Candle], path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            for c in candles:
                writer.writerow([c.timestamp, c.open, c.high, c.low, c.close, c.volume])

    def _load_cache(self, path: Path) -> list[Candle]:
        df = pd.read_csv(path)
        return [
            Candle(
                timestamp=row.timestamp,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=row.volume,
            )
            for row in df.itertuples()
        ]
