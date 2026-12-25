"""Controller del módulo ML (equivale a un @Controller de NestJS)."""
import asyncio

from fastapi import APIRouter, Depends

from ..dto.dto import NewsFeatures, NewsOut
from ..providers.providers import get_ml_service
from ..services.service import MlService

router = APIRouter(prefix="/ml", tags=["ML"])


@router.get("/sentiment")
async def analyze_sentiment(text: str, service: MlService = Depends(get_ml_service)):
    return {"text": text, "sentiment": service.analyze_sentiment(text)}


@router.get("/news", response_model=list[NewsOut])
async def news(
    symbol: str | None = None,
    days: int = 7,
    limit: int = 60,
    service: MlService = Depends(get_ml_service),
):
    items = await asyncio.to_thread(service.fetch_news, symbol, days, limit)
    return [
        NewsOut(
            title=n.title,
            source=n.source,
            url=n.url,
            published_at=n.published_at,
            sentiment=n.sentiment,
            score=n.score,
            tag=n.symbol,
        )
        for n in items
    ]


@router.get("/news/features", response_model=NewsFeatures)
async def news_features(
    symbol: str | None = None, service: MlService = Depends(get_ml_service)
):
    return await asyncio.to_thread(service.news_features, symbol)
