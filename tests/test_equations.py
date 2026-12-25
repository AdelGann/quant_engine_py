"""Tests del motor matemático (Fase 1).

Correr desde quant-engine/:
    .venv/bin/python -m pytest tests/ -v
"""
import numpy as np
import pytest

from src.modules.quant.domain import equations as eq


# --------------------------------------------------------------------- SMA
def test_sma_valores_conocidos():
    out = eq.sma([10, 20, 30, 40, 50], 3)
    assert len(out) == 5
    assert np.isnan(out[:2]).all()          # calentamiento
    assert np.allclose(out[2:], [20, 30, 40])


# --------------------------------------------------------------------- EMA
def test_ema_valores_conocidos():
    out = eq.ema([10, 11, 12, 13, 14], 3)   # alpha = 0.5, semilla SMA(3) = 11 en t=2
    assert len(out) == 5
    assert np.isnan(out[:2]).all()
    assert np.allclose(out[2:], [11, 12, 13])


def test_ema_salta_nans_iniciales():
    arr = np.array([np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0])
    out = eq.ema(arr, 3)
    assert np.isnan(out[:4]).all()          # seed SMA(1,2,3)=2 en t=4
    assert np.allclose(out[4:], [2, 3, 4])


# --------------------------------------------------------------------- RSI
def test_rsi_largo_y_rango():
    close = np.linspace(100, 120, 40)
    r = eq.rsi(close, 14)
    assert len(r) == len(close)
    valid = r[~np.isnan(r)]
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_todo_sube_da_100():
    close = np.arange(1, 40, dtype=float)        # siempre sube -> no hay pérdidas
    r = eq.rsi(close, 14)
    assert r[-1] == pytest.approx(100.0)


def test_rsi_todo_baja_da_0():
    close = np.arange(40, 1, -1, dtype=float)    # siempre baja -> no hay ganancias
    r = eq.rsi(close, 14)
    assert r[-1] == pytest.approx(0.0)


# --------------------------------------------------------------------- ATR
def test_atr_rango_constante():
    close = [100.0] * 30
    high = [101.0] * 30
    low = [99.0] * 30
    a = eq.atr(high, low, close, 14)
    assert len(a) == 30
    assert a[-1] == pytest.approx(2.0)           # TR = high-low = 2


# --------------------------------------------------- Soportes / resistencias
def test_find_support_detecta_y_agrupa():
    low = [5, 4, 3, 4, 5, 4, 3, 4, 5]
    levels = eq.find_support_levels(low, k=2)
    assert levels == [3]                         # dos mínimos en 3 -> uno solo


def test_find_resistance_simetrico():
    high = [5, 6, 7, 6, 5, 6, 7, 6, 5]
    levels = eq.find_resistance_levels(high, k=2)
    assert levels == [7]


# ------------------------------------------------------------ Divergencia RSI
def test_divergencia_lineal_da_false():
    close = [100 - i * 0.2 for i in range(40)]   # caída lineal -> RSI plano -> sin div
    out = eq.rsi_divergence(close)
    assert len(out) == len(close)
    assert not out.any()


def test_divergencia_alcista_detectada():
    data = (
        list(np.linspace(100, 80, 12))           # caída fuerte
        + list(np.linspace(81, 88, 6))           # rebote
        + list(np.linspace(88, 79, 15))          # caída suave a nuevo mínimo
    )
    out = eq.rsi_divergence(data)
    assert out.any()                             # debe detectar al menos una


# --------------------------------------------------------------------- MACD
def test_macd_largos_y_histograma():
    close = np.linspace(100, 120, 50)
    m, s, h = eq.macd(close)
    assert len(m) == len(s) == len(h) == len(close)
    valid = ~np.isnan(h)
    assert valid.any()
    assert np.allclose(h[valid], (m - s)[valid])


# ---------------------------------------------------------- Bollinger Bands
def test_bollinger_orden_y_relacion():
    close = np.linspace(100, 120, 30)
    upper, middle, lower = eq.bollinger_bands(close, period=20, num_std=2.0)
    assert len(upper) == len(middle) == len(lower) == len(close)
    assert np.isnan(middle[:19]).all()           # calentamiento
    assert np.all(upper[19:] >= middle[19:])
    assert np.all(middle[19:] >= lower[19:])


def test_bollinger_middle_es_sma():
    close = np.linspace(100, 120, 30)
    _, middle, _ = eq.bollinger_bands(close, period=20)
    sma = eq.sma(close, 20)
    assert np.allclose(middle, sma, equal_nan=True)


# ------------------------------------------ Soportes/resistencias: zonas
def test_find_support_zones_promedia_y_conta_toques():
    low = [5, 4, 3.0, 4, 5, 4, 3.04, 4, 5]
    zones = eq.find_support_zones(low, k=2)
    assert len(zones) == 1
    assert zones[0]["touches"] == 2
    assert zones[0]["level"] == pytest.approx(3.02)


def test_find_resistance_zones_promedia_y_conta_toques():
    high = [5, 6, 7.0, 6, 5, 6, 7.04, 6, 5]
    zones = eq.find_resistance_zones(high, k=2)
    assert len(zones) == 1
    assert zones[0]["touches"] == 2
    assert zones[0]["level"] == pytest.approx(7.02)


def test_eta_usa_volatilidad():
    from src.modules.quant.services.service import QuantService

    closes = np.array([100.0 * (1.01 if i % 2 else 1.0) for i in range(120)])
    info = {"nearest_support": 90.0, "nearest_resistance": 110.0}
    candles, hours, target = QuantService._eta(100.0, closes, "WAIT", info, "1d")
    assert candles is not None and candles > 1
    assert hours == pytest.approx(candles * 24)
    assert target == 90.0


def test_macd_ultimos_valores_validos():
    close = np.linspace(100, 120, 50)
    m, s, h = eq.macd(close)
    assert not np.isnan(m[-1]) and not np.isnan(s[-1]) and not np.isnan(h[-1])
