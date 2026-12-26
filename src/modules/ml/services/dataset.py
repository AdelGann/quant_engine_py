"""Carga de velas/noticias desde PostgreSQL y armado de dataset Fase 2."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from prisma import Prisma

from src.modules.ml.domain import text as ml_text
from src.modules.ml.domain.features import FEATURE_COLUMNS, build_features
from src.modules.ml.domain.labeling import (
    barriers_for_interval,
    triple_barrier_labels,
)

INTERVAL_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _interval_seconds(candles: list[Any], interval: str) -> float:
    if interval in INTERVAL_SECONDS:
        return float(INTERVAL_SECONDS[interval])
    times = [_to_utc(c.openTime) for c in candles]
    diffs = [
        (times[i] - times[i - 1]).total_seconds()
        for i in range(1, len(times))
        if (times[i] - times[i - 1]).total_seconds() > 0
    ]
    return sorted(diffs)[len(diffs) // 2] if diffs else 0.0


def drop_unclosed_candles(
    candles: list[Any], interval: str, now: datetime | None = None
) -> list[Any]:
    """Descarta la vela en formación (su cierre todavía no ocurrió)."""
    if not candles:
        return []
    now = _to_utc(now) if now else datetime.now(timezone.utc)
    bar_seconds = _interval_seconds(candles, interval)
    closed = [
        c
        for c in candles
        if _to_utc(c.openTime) + timedelta(seconds=bar_seconds) <= now
    ]
    return closed


async def load_candles(db: Prisma, symbol: str, interval: str) -> list[Any]:
    return await db.candle.find_many(
        where={"symbol": symbol.upper(), "interval": interval},
        order={"openTime": "asc"},
    )


async def load_news_for_symbol(
    db: Prisma,
    symbol: str,
    start: datetime,
    end: datetime,
    *,
    include_macro_news: bool = False,
) -> list[dict[str, Any]]:
    """Noticias que mencionan al activo (y opcionalmente MACRO), en rango + margen."""
    code = symbol.upper()
    if code.endswith("USDT"):
        code = code[: -len("USDT")]
    rows = await db.news.find_many(
        where={
            "publishedAt": {
                "gte": start - timedelta(days=2),
                "lte": end + timedelta(days=2),
            }
        },
        order={"publishedAt": "asc"},
    )
    selected: list[dict[str, Any]] = []
    for row in rows:
        matches = row.tag == code or ml_text.title_mentions_symbol(row.title, symbol)
        if include_macro_news and row.tag == "MACRO":
            matches = True
        if not matches:
            continue
        selected.append(
            {
                "title": row.title,
                "published_at": _to_utc(row.publishedAt),
                "tag": row.tag,
                "source": row.source,
                "url": row.url or "",
            }
        )
    return selected


async def build_dataset(
    db: Prisma,
    symbol: str,
    interval: str,
    *,
    tp: float | None = None,
    sl: float | None = None,
    horizon: int | None = None,
    include_macro_news: bool = False,
    drop_unclosed: bool = True,
) -> dict[str, Any]:
    symbol = symbol.upper()
    raw_candles = await load_candles(db, symbol, interval)
    candles = (
        drop_unclosed_candles(raw_candles, interval)
        if drop_unclosed
        else list(raw_candles)
    )
    if len(candles) < 30:
        raise ValueError(
            f"No hay velas cerradas suficientes para {symbol} {interval} (n={len(candles)})"
        )

    defaults = barriers_for_interval(interval)
    tp_value = float(defaults["tp"] if tp is None else tp)
    sl_value = float(defaults["sl"] if sl is None else sl)
    horizon_value = int(defaults["horizon"] if horizon is None else horizon)

    start = _to_utc(candles[0].openTime)
    end = _to_utc(candles[-1].openTime) + timedelta(
        seconds=_interval_seconds(candles, interval)
    )
    news = await load_news_for_symbol(
        db,
        symbol,
        start,
        end,
        include_macro_news=include_macro_news,
    )

    highs = [float(c.high) for c in candles]
    lows = [float(c.low) for c in candles]
    closes = [float(c.close) for c in candles]
    labels = triple_barrier_labels(
        highs, lows, closes, tp=tp_value, sl=sl_value, horizon=horizon_value
    )
    features = build_features(candles, news)

    return {
        "symbol": symbol,
        "interval": interval,
        "candles": candles,
        "news": news,
        "features": features[FEATURE_COLUMNS],
        "labels": labels,
        "barriers": {"tp": tp_value, "sl": sl_value, "horizon": horizon_value},
        "raw_candle_count": len(raw_candles),
        "candle_count": len(candles),
        "news_count": len(news),
    }
