"""Etiquetado triple barrera para Fase 2 (sin lookahead)."""
from __future__ import annotations

import numpy as np

TF_BARRIERS: dict[str, dict[str, float | int]] = {
    "1m": {"tp": 0.004, "sl": 0.002, "horizon": 15},
    "5m": {"tp": 0.006, "sl": 0.003, "horizon": 15},
    "15m": {"tp": 0.008, "sl": 0.004, "horizon": 15},
    "30m": {"tp": 0.010, "sl": 0.005, "horizon": 15},
    "1h": {"tp": 0.015, "sl": 0.008, "horizon": 15},
    "4h": {"tp": 0.03, "sl": 0.015, "horizon": 15},
    "1d": {"tp": 0.10, "sl": 0.03, "horizon": 15},
    "1w": {"tp": 0.20, "sl": 0.08, "horizon": 15},
}


def barriers_for_interval(interval: str) -> dict[str, float | int]:
    return dict(TF_BARRIERS.get(interval, TF_BARRIERS["1d"]))


def triple_barrier_labels(
    highs,
    lows,
    closes,
    tp: float = 0.10,
    sl: float = 0.03,
    horizon: int = 15,
) -> np.ndarray:
    """Y[t] = 1 si toca +tp antes que -sl en las próximas `horizon` velas; 0 si no.

    - Mira solo velas t+1..t+horizon (eso es la etiqueta, no una feature).
    - Si ambas barreras se tocan en la misma vela se asume SL primero (conservador -> 0),
      porque no se conoce el orden intrabar.
    - Time-out: 1 si close[t+horizon] > close[t], si no 0.
    - Las últimas `horizon` filas devuelven -1 (sin etiqueta).
    """
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    if not (len(highs) == n and len(lows) == n):
        raise ValueError("highs, lows y closes deben tener el mismo largo")
    if tp <= 0 or sl <= 0 or horizon < 1:
        raise ValueError("tp > 0, sl > 0 y horizon >= 1 son requeridos")

    y = np.full(n, -1, dtype=int)
    for t in range(n - horizon):
        entry = closes[t]
        if not np.isfinite(entry) or entry <= 0:
            continue
        upper = entry * (1.0 + tp)
        lower = entry * (1.0 - sl)
        label: int | None = None
        for k in range(1, horizon + 1):
            hit_up = highs[t + k] >= upper
            hit_down = lows[t + k] <= lower
            if hit_down:
                label = 0
                break
            if hit_up:
                label = 1
                break
        if label is None:
            label = 1 if closes[t + horizon] > entry else 0
        y[t] = label
    return y
