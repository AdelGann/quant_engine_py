"""RSI — Índice de Fuerza Relativa (suavizado de Wilder).

delta_t = C_t - C_{t-1}
U_t = max(delta_t, 0),  D_t = max(-delta_t, 0)
RS = avg(U) / avg(D),  RSI = 100 - 100 / (1 + RS)
"""
import numpy as np

from .wilder import wilder_smooth


def rsi(close, period: int = 14):
    close = np.asarray(close, dtype=float)
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain = wilder_smooth(gain, period)
    avg_loss = wilder_smooth(loss, period)

    # Evitar división por cero: si avg_loss == 0 => RSI = 100
    loss_safe = np.where(avg_loss == 0, 1e-10, avg_loss)
    rs = avg_gain / loss_safe
    rsi_values = 100 - 100 / (1 + rs)
    rsi_values = np.where(avg_loss == 0, 100.0, rsi_values)

    # Alinear con `close` (delta tiene un elemento menos): anteponer NaN
    return np.concatenate(([np.nan], rsi_values))
