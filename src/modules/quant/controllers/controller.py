"""Controller del módulo Quant (equivale a un @Controller de NestJS)."""
from fastapi import APIRouter, Depends, HTTPException

from ..dto.dto import AutoPredictionResponse, PredictionResponse, SeriesResponse, SignalResponse
from ..providers.providers import get_quant_service
from ..services.service import QuantService
from ..config.config import INTERVALS, PREDICT_INTERVALS, WATCHLIST


router = APIRouter(prefix="/quant", tags=["Quant"])

@router.get("/score/{symbol}", response_model=SignalResponse)
async def score(
    symbol: str,
    interval: str = "1d",
    service: QuantService = Depends(get_quant_service),
):
    return await service.compute_score(symbol, interval)


@router.get("/screener", response_model=list[SignalResponse])
async def screener(service: QuantService = Depends(get_quant_service)):
    results = []
    for symbol in WATCHLIST:
        results.append(await service.compute_score(symbol))
    return results


@router.get("/series/{symbol}", response_model=SeriesResponse)
async def series(
    symbol: str,
    interval: str = "1d",
    limit: int = 300,
    service: QuantService = Depends(get_quant_service),
):
    return await service.compute_series(symbol, interval, limit)


@router.get("/predict/{symbol}/auto", response_model=AutoPredictionResponse)
async def predict_auto(
    symbol: str,
    interval: str = "1h",
    source_interval: str | None = None,
    live_price: float | None = None,
    service: QuantService = Depends(get_quant_service),
):
    if interval not in INTERVALS:
        raise HTTPException(status_code=400, detail="interval inválido")
    if source_interval and source_interval not in INTERVALS:
        raise HTTPException(status_code=400, detail="source_interval inválido")
    return await service.auto_predict(
        symbol,
        interval=interval,
        source_interval=source_interval,
        live_price=live_price,
    )


@router.get("/predict/{symbol}", response_model=PredictionResponse)
async def predict(
    symbol: str,
    interval: str = "1h",
    hours: float = 24.0,
    target: float | None = None,
    target_pct: float | None = None,
    service: QuantService = Depends(get_quant_service),
):
    if interval not in PREDICT_INTERVALS:
        raise HTTPException(status_code=400, detail="interval debe ser 5m o 1h")
    if hours <= 0 or hours > 24 * 30:
        raise HTTPException(status_code=400, detail="hours debe estar entre 0 y 720")
    if target is None and target_pct is None:
        raise HTTPException(status_code=400, detail="indica target (precio) o target_pct (%)")
    return await service.predict(
        symbol, interval=interval, hours=hours, target=target, target_pct=target_pct
    )
