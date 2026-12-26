"""Tokenización y sentimiento léxico para titulares de noticias (Fase 2).

- `tokenize`: normaliza (minúsculas, sin acentos, sin puntuación) y quita stopwords.
- `keyword_score`: sentimiento ponderado por tokens/palabras clave (-1..+1).
- `aggregate_scored_news` / `aggregate_news_features`: features de noticias sin lookahead.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "over",
        "after", "before", "will", "can", "are", "was", "were", "has", "have",
        "its", "but", "not", "you", "your", "about", "than", "then", "they",
        "their", "what", "when", "where", "which", "while", "more", "most",
        "his", "her", "out", "per", "via", "new", "now", "how", "why",
        "who", "one", "two", "may", "could", "would", "should", "been",
        "being", "amid", "against", "between", "under", "also", "just", "says",
    }
)

POSITIVE_WEIGHTS = {
    "rally": 1.0,
    "surge": 1.0,
    "soar": 1.0,
    "soars": 1.0,
    "bullish": 1.0,
    "breakout": 1.0,
    "record": 0.6,
    "gain": 0.7,
    "gains": 0.7,
    "adoption": 0.8,
    "partnership": 0.7,
    "upgrade": 0.7,
    "approve": 0.9,
    "approved": 0.9,
    "approval": 1.0,
    "launch": 0.6,
    "institutional": 0.6,
    "accumulation": 0.7,
    "milestone": 0.7,
    "inflow": 0.7,
    "inflows": 0.7,
    "bull": 0.5,
    "rebound": 0.8,
    "recovery": 0.7,
    "high": 0.2,
    "etf": 0.2,
}

NEGATIVE_WEIGHTS = {
    "crash": -1.0,
    "plunge": -1.0,
    "plunges": -1.0,
    "drop": -0.7,
    "drops": -0.7,
    "bearish": -1.0,
    "breakdown": -1.0,
    "hack": -1.0,
    "hacked": -1.0,
    "ban": -0.9,
    "banned": -0.9,
    "lawsuit": -0.8,
    "sec": -0.5,
    "selloff": -0.8,
    "sell": -0.4,
    "fear": -0.7,
    "downgrade": -0.8,
    "regulate": -0.5,
    "regulation": -0.5,
    "loss": -0.6,
    "losses": -0.6,
    "liquidation": -0.8,
    "liquidations": -0.8,
    "collapse": -1.0,
    "warning": -0.6,
    "breach": -0.8,
    "outflow": -0.7,
    "outflows": -0.7,
    "risk": -0.3,
    "risks": -0.3,
    "laws": -0.1,
}

PHRASE_WEIGHTS = {
    "all time high": 1.0,
    "etf inflow": 1.0,
    "etf inflows": 1.0,
    "rate cut": 0.8,
    "security breach": -1.0,
    "sell off": -0.8,
    "bear market": -0.8,
    "bull market": 0.8,
    "short squeeze": 0.6,
    "profit taking": -0.5,
}

ASSET_KEYWORDS = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "ether", "eth"],
    "SOL": ["solana", "sol"],
    "LINK": ["chainlink", "link"],
    "AVAX": ["avalanche", "avax"],
    "BNB": ["bnb", "binance coin"],
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(normalize_text(text))
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


def bigrams(tokens: list[str]) -> list[str]:
    return [" ".join(pair) for pair in zip(tokens, tokens[1:])]


def phrase_ngrams(tokens: list[str]) -> list[str]:
    out: list[str] = []
    for n in (2, 3):
        out.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return out


def matched_keywords(title: str) -> list[str]:
    tokens = tokenize(title)
    hits: list[str] = []
    for tok in tokens:
        if tok in POSITIVE_WEIGHTS or tok in NEGATIVE_WEIGHTS:
            hits.append(tok)
    for phrase in phrase_ngrams(tokens):
        if phrase in PHRASE_WEIGHTS:
            hits.append(phrase)
    return hits


def keyword_score(title: str) -> float:
    """Sentimiento por tokens (-1..+1), normalizado por largo del titular."""
    tokens = tokenize(title)
    if not tokens:
        return 0.0
    values: list[float] = []
    for tok in tokens:
        if tok in POSITIVE_WEIGHTS:
            values.append(POSITIVE_WEIGHTS[tok])
        elif tok in NEGATIVE_WEIGHTS:
            values.append(NEGATIVE_WEIGHTS[tok])
    for phrase in phrase_ngrams(tokens):
        if phrase in PHRASE_WEIGHTS:
            values.append(PHRASE_WEIGHTS[phrase])
    if not values:
        return 0.0
    score = sum(values) / max(1, len(tokens))
    return max(-1.0, min(1.0, score))


def detect_tag(title: str) -> str:
    text = normalize_text(title)
    for code, words in ASSET_KEYWORDS.items():
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", text):
                return code
    return "MACRO"


def title_mentions_symbol(title: str, symbol: str) -> bool:
    code = symbol.upper()
    if code.endswith("USDT"):
        code = code[: -len("USDT")]
    words = ASSET_KEYWORDS.get(code, [code.lower()])
    text = normalize_text(title)
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _get(item: Any, *names: str) -> Any:
    if isinstance(item, dict):
        for name in names:
            if name in item:
                return item[name]
    for name in names:
        if hasattr(item, name):
            return getattr(item, name)
    raise AttributeError(f"No se encontró {names} en {type(item)!r}")


def _to_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise TypeError(f"Fecha inválida: {value!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def score_news(news: list[Any] | None) -> list[dict]:
    """Precalcula (published_at, título, score) de cada noticia una sola vez."""
    scored: list[dict] = []
    for item in news or []:
        title = str(_get(item, "title") or "")
        published = _to_dt(_get(item, "publishedAt", "published_at", "published"))
        scored.append(
            {
                "title": title,
                "published_at": published,
                "score": keyword_score(title),
            }
        )
    scored.sort(key=lambda x: x["published_at"])
    return scored


def aggregate_scored_news(scored: list[dict], as_of: Any) -> dict:
    """Features de noticias en `as_of` usando solo noticias publicadas <= as_of."""
    now = _to_dt(as_of)
    h24 = timedelta(hours=24)
    h48 = timedelta(hours=48)
    past = [n for n in scored if n["published_at"] <= now]
    last24 = [n for n in past if n["published_at"] >= now - h24]
    prev24 = [n for n in past if now - h48 <= n["published_at"] < now - h24]

    def avg(items: list[dict]) -> float:
        if not items:
            return 0.0
        return sum(float(n["score"]) for n in items) / len(items)

    avg24 = avg(last24)
    return {
        "news_sentiment": round(avg24, 4),
        "news_count_24h": len(last24),
        "news_momentum": round(avg24 - avg(prev24), 4),
    }


def aggregate_news_features(news: list[Any] | None, as_of: Any) -> dict:
    return aggregate_scored_news(score_news(news), as_of)
