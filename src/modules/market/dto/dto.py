"""DTOs del módulo Market (equivale a los dto/ de NestJS)."""
from datetime import datetime

from pydantic import BaseModel


class FetchCandlesRequest(BaseModel):
    symbol: str
    interval: str = "1d"
    limit: int = 500


class CandleResponse(BaseModel):
    symbol: str
    interval: str
    openTime: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
