"""Suavizado de Wilder: seed = SMA(period), luego recursivo (alpha = 1/period)."""
import numpy as np


def wilder_smooth(values, period: int):
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    out[: period - 1] = np.nan
    out[period - 1] = np.nanmean(values[:period])
    for t in range(period, len(values)):
        out[t] = (out[t - 1] * (period - 1) + values[t]) / period
    return out
