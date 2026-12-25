"""Análisis de sentimiento de noticias para features del modelo (Fase 2).

Convierte titulares de noticias en features numéricas:
  - news_sentiment: +1 (positivo) / 0 (neutral) / -1 (negativo)
  - news_count_24h: nº de titulares en las últimas 24h
  - news_momentum: cambio del sentimiento en 24h (ahora vs ayer)

Regla inviolable (sin lookahead): solo se usan noticias publicadas HASTA el
instante `t`. Nunca titulares futuros.
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

from ..dto.dto import NewsItem


# =============================================================================
# 1. Fuente de noticias — RSS públicos (sin API key)
# =============================================================================

FEEDS = [
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("CryptoSlate", "https://cryptoslate.com/feed/"),
]

NEWS_CACHE_SECONDS = 300

_news_cache: dict = {"ts": 0.0, "items": []}

ASSET_KEYWORDS = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "ether", "eth"],
    "SOL": ["solana", "sol"],
    "LINK": ["chainlink", "link"],
    "AVAX": ["avalanche", "avax"],
    "BNB": ["bnb", "binance coin"],
}


def _detect_tag(title: str) -> str:
    text = title.lower()
    for code, words in ASSET_KEYWORDS.items():
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", text):
                return code
    return "MACRO"


def _parse_feed(source: str, url: str, timeout: int = 12) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; Meridian/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    items = []
    for item in root.iter("item"):
        title_el = item.find("title")
        title = (title_el.text or "").strip() if title_el is not None else ""
        if not title:
            continue

        link_el = item.find("link")
        link = (link_el.text or "").strip() if link_el is not None else ""

        pub_el = item.find("pubDate")
        published = None
        if pub_el is not None and pub_el.text:
            try:
                published = parsedate_to_datetime(pub_el.text.strip())
            except Exception:
                published = None
        if published is None:
            published = datetime.now(timezone.utc)
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)

        items.append(
            {
                "title": title,
                "url": link,
                "source": source,
                "published_at": published,
            }
        )
    return items


def _sentiment_label(score: int) -> str:
    if score > 0:
        return "positivo"
    if score < 0:
        return "negativo"
    return "neutral"


def fetch_news(
    symbol: str | None = None, days: int = 7, limit: int = 60
) -> list[NewsItem]:
    """Descarga titulares recientes de RSS (CoinTelegraph, Decrypt, CryptoSlate).

    Cachea 5 min para no golpear los feeds en cada request.
    Si `symbol` viene (ej. "ETHUSDT" o "ETH"), filtra por el activo detectado.
    """
    now = time.time()
    if _news_cache["items"] and now - _news_cache["ts"] < NEWS_CACHE_SECONDS:
        raw = _news_cache["items"]
    else:
        raw = []
        seen = set()
        for source, url in FEEDS:
            try:
                for it in _parse_feed(source, url):
                    key = it["title"].lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    raw.append(it)
            except Exception:
                continue
        raw.sort(key=lambda x: x["published_at"], reverse=True)
        _news_cache["items"] = raw
        _news_cache["ts"] = now

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    items: list[NewsItem] = []
    for it in raw:
        if it["published_at"] < cutoff:
            continue
        score = analyze_sentiment(it["title"])
        items.append(
            NewsItem(
                symbol=_detect_tag(it["title"]),
                title=it["title"],
                published_at=it["published_at"],
                source=it["source"],
                url=it["url"],
                score=score,
                sentiment=_sentiment_label(score),
            )
        )

    if symbol:
        code = symbol.upper()
        if code.endswith("USDT"):
            code = code[: -len("USDT")]
        items = [n for n in items if n.symbol == code]

    return items[:limit]


# =============================================================================
# 2. Sentimiento — baseline por palabras clave (podés mejorarlo con NLP)
# =============================================================================

POSITIVE_WORDS = [
    "rally", "surge", "soar", "bullish", "breakout", "record", "gain", "adoption",
    "partnership", "upgrade", "approve", "approval", "launch", "institutional",
    "accumulation", "all-time high", "milestone",
]

NEGATIVE_WORDS = [
    "crash", "plunge", "drop", "bearish", "breakdown", "hack", "ban", "lawsuit",
    "sec", "sell-off", "selloff", "fear", "downgrade", "regulate", "regulation",
    "loss", "liquidat", "collapse", "warning",
]


def analyze_sentiment(title: str) -> int:
    """Clasifica un titular en +1 / 0 / -1 (baseline por palabras clave).

    TODO(yo): mejorar el clasificador con NLP:
      - vaderSentiment (`pip install vaderSentiment`): rápido, pensado para
        texto corto/social. `SentimentIntensityAnalyzer().polarity_scores(t)`.
      - FinBERT (transformers): modelo pre-entrenado para finanzas, más preciso
        pero más pesado.

    El baseline cuenta palabras positivas vs negativas:
      - más positivas  -> +1
      - más negativas  -> -1
      - empate/ninguna -> 0
    """
    text = title.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in text)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text)
    if pos > neg:
        return 1
    if neg > pos:
        return -1
    return 0


# =============================================================================
# 3. Agregación en features (sin lookahead)
# =============================================================================

def aggregate_sentiment(news: list[NewsItem], as_of: datetime) -> dict:
    """Calcula las features de noticias en el instante `as_of`.

    Solo usa titulares con published_at <= as_of (sin lookahead).

    Devuelve:
      {
        "news_sentiment": float,  # promedio de sentimiento en 24h (-1..1)
        "news_count_24h": int,    # nº de titulares en 24h
        "news_momentum": float,   # sentimiento(24h) - sentimiento(48h..24h)
      }
    """
    # 1. Titulares hasta `as_of` (nada del futuro)
    past = [n for n in news if n.published_at <= as_of]

    # 2. Últimas 24h
    last24 = [n for n in past if n.published_at >= as_of - timedelta(hours=24)]

    # 3. Ventana anterior (48h..24h) para el momentum
    prev24 = [
        n
        for n in past
        if as_of - timedelta(hours=48) <= n.published_at < as_of - timedelta(hours=24)
    ]

    def avg(items: list[NewsItem]) -> float:
        if not items:
            return 0.0
        return sum(analyze_sentiment(n.title) for n in items) / len(items)

    return {
        "news_sentiment": round(avg(last24), 4),
        "news_count_24h": len(last24),
        "news_momentum": round(avg(last24) - avg(prev24), 4),
    }
