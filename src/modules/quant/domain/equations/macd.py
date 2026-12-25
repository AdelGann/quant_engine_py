"""MACD — Moving Average Convergence Divergence.

MACD_line = EMA(fast) - EMA(slow)
Signal    = EMA(MACD_line, signal)
Histogram = MACD_line - Signal
"""
import numpy as np

from .ema import ema


def macd(close, fast: int = 12, slow: int = 26, signal: int = 9):
    close = np.asarray(close, dtype=float)

    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)

    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line

    return (macd_line, signal_line, histogram)
