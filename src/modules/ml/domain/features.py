"""Features de Fase 2 sin lookahead (OHLCV + noticias tokenizadas)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.modules.ml.domain import text as ml_text
from src.modules.quant.domain import equations as eq

FEATURE_COLUMNS = [
    "rsi_14",
    "rsi_cross_up_30",
    "ema50",
    "ema200",
    "above_ema200",
    "ema50_slope",
    "ema_spread",
    "atr_14",
    "atr_ratio",
    "dist_support",
    "volume_zscore",
    "ret_1",
    "ret_3",
    "ret_5",
    "news_sentiment",
    "news_count_24h",
    "news_momentum",
]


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


def _median_bar_seconds(open_times: list[datetime]) -> float:
    diffs = [
        (open_times[i] - open_times[i - 1]).total_seconds()
        for i in range(1, len(open_times))
        if (open_times[i] - open_times[i - 1]).total_seconds() > 0
    ]
    if not diffs:
        return 0.0
    return float(np.median(diffs))


def _log_returns(closes: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(len(closes), dtype=float)
    if len(closes) > k:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k:] = np.log(closes[k:] / closes[:-k])
    return out


def build_features(
    candles: list[Any],
    news: list[Any] | None = None,
    *,
    support_k: int = 5,
    support_threshold: float = 0.015,
    as_of_mode: str = "close",
) -> pd.DataFrame:
    """Devuelve un DataFrame con una fila por vela (mismo orden que `candles`).

    - Indicadores: reutiliza `quant.domain.equations` (ya son causales).
    - `dist_support`: para cada t calcula soportes con `lows[:t+1]` (sin futuro).
    - Noticias: para la vela t usa noticias con `published_at <= as_of`.
      `as_of_mode="close"` (default) usa el cierre de la vela t
      (`openTime + duración`); `"open"` usa `openTime`. Documentar cuál se usó.
    - Las filas de calentamiento quedan con NaN (se filtran al entrenar).
    """
    if not candles:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    n = len(candles)
    opens = np.array([float(_get(c, "open")) for c in candles], dtype=float)
    highs = np.array([float(_get(c, "high")) for c in candles], dtype=float)
    lows = np.array([float(_get(c, "low")) for c in candles], dtype=float)
    closes = np.array([float(_get(c, "close")) for c in candles], dtype=float)
    volumes = np.array([float(_get(c, "volume")) for c in candles], dtype=float)
    open_times = [_to_dt(_get(c, "openTime", "open_time")) for c in candles]
    bar_seconds = _median_bar_seconds(open_times)

    ema50 = eq.ema(closes, 50)
    ema200 = eq.ema(closes, 200)
    rsi14 = eq.rsi(closes, 14)
    atr14 = eq.atr(highs, lows, closes, 14)

    rsi_cross_up_30 = np.zeros(n, dtype=float)
    if n > 1:
        rsi_cross_up_30[1:] = (
            (rsi14[:-1] < 30) & (rsi14[1:] >= 30)
        ).astype(float)

    above_ema200 = (closes > ema200).astype(float)

    ema50_slope = np.full(n, np.nan, dtype=float)
    if n > 5:
        ema50_slope[5:] = ema50[5:] - ema50[:-5]

    with np.errstate(divide="ignore", invalid="ignore"):
        ema_spread = (ema50 - ema200) / ema200
        atr_ratio = atr14 / closes

    vol_series = pd.Series(volumes)
    vol_mean = vol_series.rolling(20).mean().to_numpy()
    vol_std = vol_series.rolling(20).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        volume_zscore = np.where(vol_std > 0, (volumes - vol_mean) / vol_std, 0.0)

    ret_1 = _log_returns(closes, 1)
    ret_3 = _log_returns(closes, 3)
    ret_5 = _log_returns(closes, 5)

    dist_support = np.full(n, np.nan, dtype=float)
    for t in range(20, n):
        levels = eq.find_support_levels(
            lows[: t + 1], k=support_k, threshold=support_threshold
        )
        below = [s for s in levels if s <= closes[t]]
        if below:
            support = max(below)
            if support > 0:
                dist_support[t] = (closes[t] - support) / support * 100.0

    scored_news = ml_text.score_news(news)
    news_sentiment = np.zeros(n, dtype=float)
    news_count_24h = np.zeros(n, dtype=float)
    news_momentum = np.zeros(n, dtype=float)
    if scored_news:
        for t in range(n):
            as_of = (
                open_times[t] + timedelta(seconds=bar_seconds)
                if as_of_mode == "close"
                else open_times[t]
            )
            f = ml_text.aggregate_scored_news(scored_news, as_of)
            news_sentiment[t] = f["news_sentiment"]
            news_count_24h[t] = f["news_count_24h"]
            news_momentum[t] = f["news_momentum"]

    df = pd.DataFrame(
        {
            "rsi_14": rsi14,
            "rsi_cross_up_30": rsi_cross_up_30,
            "ema50": ema50,
            "ema200": ema200,
            "above_ema200": above_ema200,
            "ema50_slope": ema50_slope,
            "ema_spread": ema_spread,
            "atr_14": atr14,
            "atr_ratio": atr_ratio,
            "dist_support": dist_support,
            "volume_zscore": volume_zscore,
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_5": ret_5,
            "news_sentiment": news_sentiment,
            "news_count_24h": news_count_24h,
            "news_momentum": news_momentum,
        }
    )
    df = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return df
