"""Resistencias: máximos locales + clustering con conteo de toques."""
import numpy as np


def find_resistance_zones(high, k: int = 5, threshold: float = 0.015):
    """Zonas de resistencia: [{"level": float, "touches": int}].

    Simétrico a soportes: máximo local + agrupación <= 1.5% + promedio y toques.
    """
    high = np.asarray(high, dtype=float)

    local_maxs = []
    for t in range(k, len(high) - k):
        window = high[t - k : t + k + 1]
        if high[t] == window.max():
            local_maxs.append(high[t])

    clusters: list[list[float]] = []
    for val in sorted(local_maxs):
        if clusters and abs(val - clusters[-1][0]) / clusters[-1][0] <= threshold:
            clusters[-1].append(val)
        else:
            clusters.append([val])

    return [
        {"level": float(sum(c) / len(c)), "touches": len(c)} for c in clusters
    ]


def find_resistance_levels(high, k: int = 5, threshold: float = 0.015):
    """Niveles de resistencia (promedio de cada zona), ordenados."""
    return [z["level"] for z in find_resistance_zones(high, k, threshold)]
