"""Controller del módulo Market (equivale a un @Controller de NestJS)."""
import asyncio

from fastapi import APIRouter, Depends

from ..dto.dto import CandleResponse, FetchCandlesRequest
from ..providers.providers import get_market_service
from ..services.service import MarketService

router = APIRouter(prefix="/market", tags=["Market"])


@router.get("/symbols")
async def list_symbols(quote: str = "USDT", service: MarketService = Depends(get_market_service)):
    return service.fetch_symbols(quote)


@router.get("/tickers")
async def list_tickers(quote: str = "USDT", service: MarketService = Depends(get_market_service)):
    return service.fetch_tickers(quote)


@router.get("/futures")
async def list_futures(quote: str = "USDT", service: MarketService = Depends(get_market_service)):
    return service.fetch_futures_tickers(quote)


@router.get("/stocks")
async def list_stocks(service: MarketService = Depends(get_market_service)):
    return await asyncio.to_thread(service.fetch_stocks)


@router.post("/candles/fetch")
async def fetch_candles(body: FetchCandlesRequest, service: MarketService = Depends(get_market_service)):
    count = await service.fetch_and_store(body.symbol, body.interval, body.limit)
    return {"symbol": body.symbol, "interval": body.interval, "stored": count}


@router.get("/candles", response_model=list[CandleResponse])
async def list_candles(
    symbol: str,
    interval: str = "1d",
    limit: int = 100,
    service: MarketService = Depends(get_market_service),
):
    return await service.list_candles(symbol, interval, limit)
