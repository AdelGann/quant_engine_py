"""DTOs del módulo ML."""
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel


@dataclass
class NewsItem:
    symbol: str  # activo relacionado (ej. "BTC", "ETH", "MACRO")
    title: str  # titular
    published_at: datetime
    source: str = ""
    url: str = ""
    score: int = 0  # +1 / 0 / -1
    sentiment: str = "neutral"  # "positivo" | "negativo" | "neutral"


class NewsOut(BaseModel):
    title: str
    source: str = ""
    url: str = ""
    published_at: datetime
    sentiment: str
    score: int
    tag: str


class NewsFeatures(BaseModel):
    news_sentiment: float
    news_count_24h: int
    news_momentum: float
