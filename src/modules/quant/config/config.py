"""Constantes del módulo Quant: pesos del scorer."""

# Ver docs/articulo_cientifico.md §3.5
W_TREND = 0.25
W_SUPPORT = 0.35
W_RSI = 0.25
W_VOLUME = 0.15

WATCHLIST = ["SOLUSDT", "ETHUSDT", "LINKUSDT", "AVAXUSDT", "BTCUSDT", "BNBUSDT"]

INTERVALS = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]

# Duración de cada vela en horas (para estimar plazos)
INTERVAL_HOURS = {
    "1m": 1 / 60,
    "5m": 5 / 60,
    "15m": 15 / 60,
    "30m": 30 / 60,
    "1h": 1.0,
    "4h": 4.0,
    "1d": 24.0,
    "1w": 168.0,
}

# Timeframes permitidos para el predictor (horizontes en horas)
PREDICT_INTERVALS = ["5m", "1h"]

# Plazos del predictor automático.
# Cada "run" comparte una simulación Monte Carlo (velas base + pasos totales) y
# registra resultados en sus checkpoints (pasos), garantizando que P(tocar) sea
# monótona con el plazo. session = muestrear por hora UTC del día.
PREDICT_RUNS = [
    {
        "base": "1m",
        "steps": 1,
        "session": False,
        "horizons": [{"key": "1min", "label": "1 minuto", "hours": 1 / 60, "checkpoint": 1}],
    },
    {
        "base": "1h",
        "steps": 720,
        "session": True,
        "horizons": [
            {"key": "1h", "label": "1 hora", "hours": 1.0, "checkpoint": 1},
            {"key": "1d", "label": "1 día", "hours": 24.0, "checkpoint": 24},
            {"key": "1w", "label": "1 semana", "hours": 168.0, "checkpoint": 168},
            {"key": "1mo", "label": "1 mes", "hours": 720.0, "checkpoint": 720},
        ],
    },
]

# Amortiguación de la deriva empírica: keep_k = 1 / (1 + horas_transcurridas / DAMP).
# Así a plazos cortos se conserva el momentum reciente y a plazos largos la deriva
# tiende a 0 (evita extrapolar una caída reciente durante un mes entero).
PREDICT_DRIFT_DAMP_HOURS = 6.0

# % por defecto si no hay soporte/resistencia
PREDICT_DEFAULT_MOVE_PCT = {"5m": 0.5, "1h": 1.5}


# Ventana de pivote (velas a cada lado) para detectar mínimos/máximos locales según timeframe.
# Timeframes altos usan ventanas más cortas para no ignorar los swings recientes.
PIVOT_K = {
    "1m": 5,
    "5m": 5,
    "15m": 4,
    "30m": 4,
    "1h": 3,
    "4h": 3,
    "1d": 2,
    "1w": 2,
}
