"""Servicio del módulo Market (solo la clase; la DI va en providers.py)."""
from __future__ import annotations

from datetime import datetime, timezone

import requests
import yfinance as yf
from prisma import Prisma

from ..config.config import (
    BINANCE_EXCHANGE_INFO_URL,
    BINANCE_FUTURES_TICKER_URL,
    BINANCE_KLINES_URL,
    BINANCE_PRICE_URL,
    BINANCE_TICKER_URL,
    STOCK_ASSETS,
    _stocks_cache,
)


class MarketService:
    def __init__(self, db: Prisma):
        self.db = db

    def fetch_symbols(self, quote: str = "USDT") -> list[dict]:
        """Devuelve todos los pares spot de Binance con el quote dado."""
        resp = requests.get(BINANCE_EXCHANGE_INFO_URL, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        symbols = []
        for s in data.get("symbols", []):
            if s.get("status") == "TRADING" and s.get("quoteAsset") == quote:
                symbols.append(
                    {
                        "symbol": s["symbol"],
                        "baseAsset": s["baseAsset"],
                        "quoteAsset": s["quoteAsset"],
                    }
                )
        symbols.sort(key=lambda x: x["baseAsset"])
        return symbols

    def fetch_tickers(self, quote: str = "USDT") -> list[dict]:
        """Devuelve precio y cambio 24h de todos los pares con el quote dado."""
        resp = requests.get(BINANCE_TICKER_URL, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        tickers = []
        for t in data:
            sym = t.get("symbol", "")
            if quote and not sym.endswith(quote):
                continue
            tickers.append(
                {
                    "symbol": sym,
                    "baseAsset": sym[: -len(quote)] if quote else sym,
                    "price": float(t.get("lastPrice") or 0),
                    "change_24h": float(t.get("priceChangePercent") or 0),
                    "quoteVolume": float(t.get("quoteVolume") or 0),
                }
            )
        tickers.sort(key=lambda x: x["baseAsset"])
        return tickers

    def fetch_prices(self, symbols: list[str] | None = None) -> dict[str, float]:
        """Precio actual (liviano) de todos los símbolos o de los indicados."""
        resp = requests.get(BINANCE_PRICE_URL, timeout=15)
        resp.raise_for_status()
        prices = {t["symbol"]: float(t["price"]) for t in resp.json()}
        if symbols is not None:
            return {s: prices[s] for s in symbols if s in prices}
        return prices

    def fetch_futures_tickers(self, quote: str = "USDT") -> list[dict]:
        """Devuelve precio y cambio 24h de los futuros perpetuos (USDⓈ-M)."""
        resp = requests.get(BINANCE_FUTURES_TICKER_URL, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        tickers = []
        for t in data:
            sym = t.get("symbol", "")
            if "_" in sym:  # descartar futuros con vencimiento (quarterly)
                continue
            if quote and not sym.endswith(quote):
                continue
            tickers.append(
                {
                    "symbol": sym,
                    "baseAsset": sym[: -len(quote)] if quote else sym,
                    "price": float(t.get("lastPrice") or 0),
                    "change_24h": float(t.get("priceChangePercent") or 0),
                    "quoteVolume": float(t.get("quoteVolume") or 0),
                }
            )
        tickers.sort(key=lambda x: x["baseAsset"])
        return tickers

    def fetch_stocks(self) -> list[dict]:
        """Devuelve precio y cambio diario de acciones, ETFs y futuros tradicionales."""
        import time

        now = time.time()
        if _stocks_cache["data"] is not None and now - _stocks_cache["ts"] < 300:
            return _stocks_cache["data"]

        data = yf.download(STOCK_ASSETS, period="5d", interval="1d", group_by="ticker", progress=False)
        result = []
        for t in STOCK_ASSETS:
            try:
                if t not in data.columns.get_level_values(0):
                    continue
                closes = data[t]["Close"].dropna()
                if len(closes) < 2:
                    continue
                price = float(closes.iloc[-1])
                prev = float(closes.iloc[-2])
                change = (price - prev) / prev * 100 if prev else 0.0
                result.append(
                    {
                        "symbol": t,
                        "baseAsset": t.replace("=X", "").replace("=F", ""),
                        "price": round(price, 4),
                        "change_24h": round(change, 4),
                        "quoteVolume": 0,
                    }
                )
            except Exception:
                continue
        result.sort(key=lambda x: x["baseAsset"])
        _stocks_cache["data"] = result
        _stocks_cache["ts"] = now
        return result

    async def fetch_and_store(self, symbol: str, interval: str, limit: int = 500) -> int:
        """Descarga velas de Binance y las guarda con upsert (idempotente)."""
        candles = self._fetch_klines(symbol, interval, limit)
        await self._upsert_candles(symbol, interval, candles)
        return len(candles)

    async def list_candles(self, symbol: str, interval: str = "1d", limit: int = 100):
        """Lee las últimas `limit` velas guardadas y las devuelve en orden cronológico."""
        candles = await self.db.candle.find_many(
            where={"symbol": symbol, "interval": interval},
            order={"openTime": "desc"},
            take=limit,
        )
        return list(reversed(candles))

    def _fetch_klines(self, symbol: str, interval: str, limit: int) -> list[dict]:
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
        resp.raise_for_status()
        raw = resp.json()
        return [
            {
                "openTime": datetime.fromtimestamp(int(k[0]) / 1000, tz=timezone.utc),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            }
            for k in raw
        ]

    async def _upsert_candles(self, symbol: str, interval: str, candles: list[dict]) -> None:
        for c in candles:
            await self.db.candle.upsert(
                where={
                    "symbol_interval_openTime": {
                        "symbol": symbol,
                        "interval": interval,
                        "openTime": c["openTime"],
                    }
                },
                data={
                    "create": {"symbol": symbol, "interval": interval, **c},
                    "update": {k: v for k, v in c.items() if k != "openTime"},
                },
            )
