"""Tests del predictor (Fase 1: probabilidad por volatilidad)."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from src.modules.quant.controllers.controller import router as quant_router
from src.modules.quant.providers.providers import get_quant_service
from src.modules.quant.services.service import QuantService


class FakePredictService:
    def __init__(self):
        self.calls = []

    async def predict(self, symbol, interval="1h", hours=24.0, target=None, target_pct=None):
        self.calls.append((symbol, interval, hours, target, target_pct))
        return {
            "symbol": symbol,
            "interval": interval,
            "prob_touch": 0.5,
            "prob_close": 0.25,
            "target": target if target is not None else 100.0,
            "target_mode": "absolute" if target is not None else "relative",
        }


def make_client(fake):
    app = FastAPI()
    app.include_router(quant_router, prefix="/api/v1")
    app.dependency_overrides[get_quant_service] = lambda: fake
    return TestClient(app)


def test_predict_absoluto_ok():
    fake = FakePredictService()
    r = make_client(fake).get(
        "/api/v1/quant/predict/ETHUSDT?interval=1h&hours=24&target=1600"
    )
    assert r.status_code == 200
    assert r.json()["target_mode"] == "absolute"
    assert fake.calls[0][3] == 1600.0


def test_predict_relativo_ok():
    fake = FakePredictService()
    r = make_client(fake).get(
        "/api/v1/quant/predict/ETHUSDT?interval=5m&hours=6&target_pct=2"
    )
    assert r.status_code == 200
    assert r.json()["target_mode"] == "relative"
    assert fake.calls[0][4] == 2.0


def test_predict_intervalo_invalido_da_400():
    r = make_client(FakePredictService()).get(
        "/api/v1/quant/predict/ETHUSDT?interval=1d&hours=24&target=1600"
    )
    assert r.status_code == 400


def test_predict_sin_target_da_400():
    r = make_client(FakePredictService()).get(
        "/api/v1/quant/predict/ETHUSDT?interval=1h&hours=24"
    )
    assert r.status_code == 400


def test_predict_hours_invalido_da_400():
    r = make_client(FakePredictService()).get(
        "/api/v1/quant/predict/ETHUSDT?interval=1h&hours=0&target=1600"
    )
    assert r.status_code == 400


def test_first_passage_en_el_precio_es_prob_1():
    touch, close = QuantService._first_passage(100.0, 100.0, 0.01, 24)
    assert touch == pytest.approx(1.0)
    assert close == pytest.approx(0.5)


def test_first_passage_target_lejano_es_poco_probable():
    cerca = QuantService._first_passage(100.0, 101.0, 0.01, 24)
    lejos = QuantService._first_passage(100.0, 150.0, 0.01, 24)
    assert lejos[0] < cerca[0]
    assert 0.0 <= lejos[0] <= 1.0


def test_first_passage_simetrico_arriba_abajo():
    up = QuantService._first_passage(100.0, 105.0, 0.01, 24)
    down = QuantService._first_passage(100.0, 100.0 / 1.05, 0.01, 24)
    assert up[0] == pytest.approx(down[0])


class FakeAutoPredictService:
    def __init__(self):
        self.calls = []

    async def auto_predict(self, symbol, interval="1h", source_interval=None, live_price=None):
        self.calls.append((symbol, interval, source_interval, live_price))
        return {
            "symbol": symbol,
            "interval": interval,
            "price": 100.0,
            "sigma_hour": 0.01,
            "up": {"target": 101.0, "target_source": "resistance", "distance_pct": 1.0},
            "down": {"target": 99.0, "target_source": "support", "distance_pct": -1.0},
            "period": {
                "window_interval": source_interval or interval,
                "candles": 300,
                "high": {"target": 120.0, "target_source": "period_high", "distance_pct": 20.0},
                "low": {"target": 80.0, "target_source": "period_low", "distance_pct": -20.0},
            },
            "horizons": [
                {
                    "key": "1h",
                    "label": "1 hora",
                    "hours": 1.0,
                    "base": "5m",
                    "steps": 12,
                    "range_low": 99.0,
                    "range_high": 101.0,
                    "max_reached": {"p25": 99.5, "p50": 100.5, "p75": 101.5},
                    "min_reached": {"p25": 98.5, "p50": 99.5, "p75": 100.0},
                    "up": {"prob_touch": 0.3, "prob_close": 0.15, "prob_first": 0.2},
                    "down": {"prob_touch": 0.2, "prob_close": 0.1, "prob_first": 0.1},
                    "period_high": {"prob_touch": 0.05, "prob_close": 0.02, "prob_first": 0.04},
                    "period_low": {"prob_touch": 0.01, "prob_close": 0.005, "prob_first": 0.01},
                    "prob_none": 0.7,
                    "extreme_none": 0.95,
                }
            ],
            "paths": 2000,
            "method": "historical_bootstrap_monte_carlo",
        }


def test_predict_auto_ok():
    fake = FakeAutoPredictService()
    r = make_client(fake).get(
        "/api/v1/quant/predict/ETHUSDT/auto?interval=5m&source_interval=1d"
    )
    assert r.status_code == 200
    data = r.json()
    assert data["horizons"][0]["up"]["prob_touch"] == 0.3
    assert data["horizons"][0]["up"]["prob_first"] == 0.2
    assert data["horizons"][0]["period_high"]["prob_touch"] == 0.05
    assert data["period"]["window_interval"] == "1d"
    assert data["horizons"][0]["prob_none"] == 0.7
    assert data["down"]["target"] == 99.0
    assert data["method"] == "historical_bootstrap_monte_carlo"
    assert fake.calls[0] == ("ETHUSDT", "5m", "1d", None)


def test_predict_auto_acepta_live_price():
    fake = FakeAutoPredictService()
    r = make_client(fake).get(
        "/api/v1/quant/predict/ETHUSDT/auto?interval=1h&live_price=101.5"
    )
    assert r.status_code == 200
    assert fake.calls[0][3] == 101.5


def test_predict_auto_source_interval_invalido_da_400():
    r = make_client(FakeAutoPredictService()).get(
        "/api/v1/quant/predict/ETHUSDT/auto?interval=1h&source_interval=foo"
    )
    assert r.status_code == 400


def test_predict_auto_intervalo_invalido_da_400():
    r = make_client(FakeAutoPredictService()).get(
        "/api/v1/quant/predict/ETHUSDT/auto?interval=foo"
    )
    assert r.status_code == 400


def test_predict_auto_acepta_cualquier_intervalo():
    r = make_client(FakeAutoPredictService()).get(
        "/api/v1/quant/predict/ETHUSDT/auto?interval=1d"
    )
    assert r.status_code == 200


def test_prob_mas_horas_mas_probabilidad():
    p1, _ = QuantService._prob_for_hours(100.0, 105.0, 0.01, 1.0)
    p2, _ = QuantService._prob_for_hours(100.0, 105.0, 0.01, 24.0)
    assert p1 < p2
    assert 0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0


def test_bootstrap_alcista_toca_arriba_primero():
    from types import SimpleNamespace

    candles = []
    prev = 100.0
    for _ in range(60):
        o = prev
        c = o * 1.01
        candles.append(SimpleNamespace(open=o, high=c, low=o, close=c))
        prev = c

    sim = QuantService._simulate_horizon(
        100.0,
        102.0,
        95.0,
        candles,
        steps=5,
        session=False,
        base_hours=1.0,
        start_hour=0.0,
        paths=500,
        seed=42,
    )
    assert sim["prob_touch_up"] == 1.0
    assert sim["prob_first_up"] == 1.0
    assert sim["prob_none"] == 0.0
    assert sim["prob_close_up"] == 1.0


def test_bootstrap_checkpoints_monotono():
    from types import SimpleNamespace
    import numpy as np

    rng = np.random.default_rng(1)
    candles = []
    p = 100.0
    for _ in range(200):
        o = p
        c = o * float(np.exp(rng.normal(0, 0.01)))
        candles.append(
            SimpleNamespace(open=o, high=max(o, c) * 1.003, low=min(o, c) * 0.997, close=c)
        )
        p = c

    out = QuantService._simulate_checkpoints(
        100.0,
        104.0,
        96.0,
        candles,
        steps=50,
        checkpoints=[10, 30, 50],
        session=False,
        base_hours=1.0,
        start_hour=0.0,
        paths=500,
        seed=7,
    )
    assert out[10]["prob_touch_up"] <= out[30]["prob_touch_up"] <= out[50]["prob_touch_up"]
    assert out[10]["prob_touch_down"] <= out[30]["prob_touch_down"] <= out[50]["prob_touch_down"]
    assert out[10]["prob_none"] >= out[30]["prob_none"] >= out[50]["prob_none"]
