"""Bandas de Bollinger.

middle = SMA(close, period)
upper/lower = middle ± num_std * std
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def bollinger_bands(close, period: int = 20, num_std: float = 2.0):
    close = np.asarray(close, dtype=float)

    windows = sliding_window_view(close, period)
    middles = windows.mean(axis=1)
    stds = windows.std(axis=1)
    uppers = middles + num_std * stds
    lowers = middles - num_std * stds

    pad = np.full(period - 1, np.nan)

    return (
        np.concatenate([pad, uppers]),
        np.concatenate([pad, middles]),
        np.concatenate([pad, lowers]),
    )
