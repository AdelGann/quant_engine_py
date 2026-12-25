"""SMA — Media Móvil Simple."""
import numpy as np


def sma(close, period):
    close = np.asarray(close, dtype=float)
    out = np.full(len(close), np.nan)

    for t in range(period - 1, len(close)):
        window = close[t - period + 1 : t + 1]
        out[t] = window.mean()

    return out
