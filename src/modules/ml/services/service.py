"""Servicio del módulo ML (solo la clase; la DI va en providers.py)."""
from __future__ import annotations

from datetime import datetime, timezone

from ..domain import sentiment


class MlService:
    def analyze_sentiment(self, text: str) -> int:
        return sentiment.analyze_sentiment(text)

    def fetch_news(self, symbol: str | None = None, days: int = 7, limit: int = 60):
        return sentiment.fetch_news(symbol, days=days, limit=limit)

    def news_features(self, symbol: str | None = None) -> dict:
        items = sentiment.fetch_news(symbol, days=7, limit=100)
        return sentiment.aggregate_sentiment(items, datetime.now(timezone.utc))
