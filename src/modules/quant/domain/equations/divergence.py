"""Divergencia de RSI (alcista): precio hace mínimo más bajo, RSI mínimo más alto."""
import numpy as np

from .rsi import rsi


def rsi_divergence(close, period: int = 14, lookback: int = 5) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    r = rsi(close, period)
    out = np.zeros(len(close), dtype=bool)

    for i in range(2 * lookback, len(close)):
        act_window = close[i - lookback + 1 : i + 1]
        prev_window = close[i - 2 * lookback + 1 : i - lookback + 1]

        actual_idx = (i - lookback + 1) + act_window.argmin()
        prev_idx = (i - 2 * lookback + 1) + prev_window.argmin()

        if close[actual_idx] < close[prev_idx] and r[actual_idx] > r[prev_idx]:
            out[i] = True

    return out
