"""Soportes: mínimos locales + clustering con conteo de toques."""
import numpy as np


def find_support_zones(low, k: int = 5, threshold: float = 0.015):
    """Zonas de soporte: [{"level": float, "touches": int}].

    Un punto t es mínimo local si low[t] = min(low[t-k .. t+k]).
    Se agrupan los mínimos a distancia <= threshold (1.5%) entre sí;
    el nivel de la zona es el promedio del grupo y `touches` cuántos toques tuvo.
    """
    low = np.asarray(low, dtype=float)

    local_mins = []
    for t in range(k, len(low) - k):
        window = low[t - k : t + k + 1]
        if low[t] == window.min():
            local_mins.append(low[t])

    clusters: list[list[float]] = []
    for val in sorted(local_mins):
        if clusters and abs(val - clusters[-1][0]) / clusters[-1][0] <= threshold:
            clusters[-1].append(val)
        else:
            clusters.append([val])

    return [
        {"level": float(sum(c) / len(c)), "touches": len(c)} for c in clusters
    ]


def find_support_levels(low, k: int = 5, threshold: float = 0.015):
    """Niveles de soporte (promedio de cada zona), ordenados."""
    return [z["level"] for z in find_support_zones(low, k, threshold)]
