"""EMA — Media Móvil Exponencial con semilla SMA (como TradingView).

alpha = 2 / (N + 1)
EMA_t = alpha * C_t + (1 - alpha) * EMA_{t-1}
La serie arranca con SMA(N) en t = N-1; antes devuelve NaN.
"""
import numpy as np


def ema(close, period: int):
    close = np.asarray(close, dtype=float)
    out = np.full_like(close, np.nan)
    n = len(close)

    # Saltar NaNs iniciales (útil para la señal del MACD)
    start = 0
    while start < n and np.isnan(close[start]):
        start += 1
    seed_end = start + period - 1
    if seed_end >= n:
        return out

    alpha = 2.0 / (period + 1)
    out[seed_end] = float(np.mean(close[start : start + period]))
    for t in range(seed_end + 1, n):
        out[t] = alpha * close[t] + (1.0 - alpha) * out[t - 1]
    return out
