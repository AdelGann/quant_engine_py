"""ATR — Average True Range (suavizado de Wilder).

TR_t = max(H - L, |H - C_{t-1}|, |L - C_{t-1}|)
ATR_t = Wilder(TR, period)
"""
import numpy as np

from .wilder import wilder_smooth


def atr(high, low, close, period: int = 14):
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)

    prev_close = np.empty_like(close)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]

    tr = np.maximum.reduce(
        [high - low, np.abs(high - prev_close), np.abs(low - prev_close)]
    )
    return wilder_smooth(tr, period)
