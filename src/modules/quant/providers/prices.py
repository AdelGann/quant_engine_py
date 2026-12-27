"""Precios en vivo de Binance para el WebSocket del screener (cliente mínimo)."""
from __future__ import annotations

import requests

BINANCE_PRICE_URL = "https://api.binance.com/api/v3/ticker/price"


def fetch_prices(symbols: list[str] | None = None) -> dict[str, float]:
    resp = requests.get(BINANCE_PRICE_URL, timeout=15)
    resp.raise_for_status()
    prices = {t["symbol"]: float(t["price"]) for t in resp.json()}
    if symbols is not None:
        return {s: prices[s] for s in symbols if s in prices}
    return prices
