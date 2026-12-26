"""Servicio del módulo ML: consume noticias guardadas por NestJS en PostgreSQL."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from prisma import Prisma

from ..domain import sentiment
from ..dto.dto import NewsItem


class MlService:
    def __init__(self, db: Prisma | None = None):
        self.db = db

    def analyze_sentiment(self, text: str) -> int:
        return sentiment.analyze_sentiment(text)

    async def fetch_news(
        self, symbol: str | None = None, days: int = 7, limit: int = 60
    ) -> list[NewsItem]:
        """Lee noticias desde la tabla News (recopilada por NestJS).

        Si todavía no hay filas (p. ej. DB recién creada), cae al RSS directo.
        """
        if self.db is not None:
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(days=days)
                code = None
                if symbol:
                    code = symbol.upper()
                    if code.endswith("USDT"):
                        code = code[: -len("USDT")]
                where: dict = {"publishedAt": {"gte": cutoff}}
                if code:
                    where["tag"] = code
                rows = await self.db.news.find_many(
                    where=where,
                    order={"publishedAt": "desc"},
                    take=limit,
                )
                if rows:
                    items: list[NewsItem] = []
                    for r in rows:
                        published = r.publishedAt
                        if published.tzinfo is None:
                            published = published.replace(tzinfo=timezone.utc)
                        items.append(
                            NewsItem(
                                symbol=r.tag,
                                title=r.title,
                                published_at=published,
                                source=r.source,
                                url=r.url or "",
                                score=r.score,
                                sentiment=r.sentiment,
                            )
                        )
                    return items
            except Exception:
                pass
        return sentiment.fetch_news(symbol, days=days, limit=limit)

    async def news_features(self, symbol: str | None = None) -> dict:
        items = await self.fetch_news(symbol, days=7, limit=100)
        return sentiment.aggregate_sentiment(items, datetime.now(timezone.utc))
