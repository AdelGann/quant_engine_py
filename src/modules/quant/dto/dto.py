"""DTOs del módulo Quant (equivale a los dto/ de NestJS)."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class SignalResponse(BaseModel):
    symbol: str
    price: Optional[float] = None
    change_24h: Optional[float] = None
    score: float
    rsi: float
    ema200: float
    ema_state: Optional[str] = None
    support: Optional[float] = None
    dist_support: Optional[float] = None
    support_touches: Optional[int] = None
    resistance: Optional[float] = None
    dist_resistance: Optional[float] = None
    resistance_touches: Optional[int] = None
    rsi_divergence: Optional[bool] = None
    macd_line: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    action: str
    error: Optional[str] = None
    trend_score: Optional[float] = None
    support_score: Optional[float] = None
    rsi_score: Optional[float] = None
    volume_score: Optional[float] = None
    eta_candles: Optional[int] = None
    eta_hours: Optional[float] = None
    eta_target: Optional[float] = None


class PredictionResponse(BaseModel):
    symbol: str
    interval: Optional[str] = None
    price: Optional[float] = None
    target: Optional[float] = None
    target_mode: Optional[str] = None
    direction: Optional[str] = None
    distance_pct: Optional[float] = None
    horizon_hours: Optional[float] = None
    horizon_candles: Optional[int] = None
    sigma: Optional[float] = None
    prob_touch: Optional[float] = None
    prob_close: Optional[float] = None
    method: Optional[str] = None
    error: Optional[str] = None


class SeriesPoint(BaseModel):
    openTime: datetime
    ema50: Optional[float] = None
    ema200: Optional[float] = None


class SeriesResponse(BaseModel):
    symbol: str
    interval: str
    points: list[SeriesPoint]
    error: Optional[str] = None


class TargetInfo(BaseModel):
    target: float
    target_source: Optional[str] = None
    distance_pct: Optional[float] = None


class HorizonSide(BaseModel):
    prob_touch: Optional[float] = None
    prob_close: Optional[float] = None
    prob_first: Optional[float] = None


class PeriodTargets(BaseModel):
    window_interval: str
    candles: int
    high: Optional[TargetInfo] = None
    low: Optional[TargetInfo] = None


class ReachedQuantiles(BaseModel):
    p25: float
    p50: float
    p75: float


class HorizonPrediction(BaseModel):
    key: str
    label: str
    hours: float
    base: Optional[str] = None
    steps: Optional[int] = None
    n_candles: Optional[int] = None
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    max_reached: Optional[ReachedQuantiles] = None
    min_reached: Optional[ReachedQuantiles] = None
    close_above: Optional[float] = None
    close_below: Optional[float] = None
    up: HorizonSide
    down: HorizonSide
    period_high: Optional[HorizonSide] = None
    period_low: Optional[HorizonSide] = None
    prob_none: Optional[float] = None
    extreme_none: Optional[float] = None


class AutoPredictionResponse(BaseModel):
    symbol: str
    interval: Optional[str] = None
    price: Optional[float] = None
    sigma: Optional[float] = None
    sigma_hour: Optional[float] = None
    up: Optional[TargetInfo] = None
    down: Optional[TargetInfo] = None
    period: Optional[PeriodTargets] = None
    horizons: list[HorizonPrediction] = []
    paths: Optional[int] = None
    method: Optional[str] = None
    error: Optional[str] = None
