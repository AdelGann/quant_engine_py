"""Tests del WebSocket del screener.

No tocan la DB ni Binance: reemplazan QuantService y fetch_prices por fakes.
"""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.modules.quant.config.config import WATCHLIST
from src.modules.quant.controllers import ws_controller
from src.modules.quant.controllers.ws_controller import router as ws_router
from src.modules.quant.providers.providers import get_quant_service


def fake_prices(symbols=None):
    return {s: 100.0 for s in (symbols or WATCHLIST)}


class FakeQuantService:
    def __init__(self):
        self.received_live_price = {}
        self.received_interval = {}

    async def compute_score(self, symbol, interval="1d", live_price=None):
        self.received_live_price[symbol] = live_price
        self.received_interval[symbol] = interval
        return {"symbol": symbol, "score": 80, "action": "BUY", "error": None}


class FakeQuantServiceWithError:
    async def compute_score(self, symbol, interval="1d", live_price=None):
        if symbol == WATCHLIST[0]:
            return {"symbol": symbol, "score": 0, "error": "insufficient data"}
        return {"symbol": symbol, "score": 60, "action": "WAIT", "error": None}


def make_client(monkeypatch, factory=FakeQuantService):
    monkeypatch.setattr(ws_controller, "fetch_prices", fake_prices)
    app = FastAPI()
    app.include_router(ws_router, prefix="/api/v1")
    app.dependency_overrides[get_quant_service] = lambda: factory()
    return TestClient(app)


def test_ws_empuja_un_score_por_simbolo(monkeypatch):
    monkeypatch.setattr(ws_controller, "INTERVAL_SECONDS", 0.01)
    with make_client(monkeypatch).websocket_connect("/api/v1/ws/screener") as ws:
        data = ws.receive_json()

    assert isinstance(data, list)
    assert len(data) == len(WATCHLIST)
    assert {s["symbol"] for s in data} == set(WATCHLIST)
    assert all(s["score"] == 80 and s["action"] == "BUY" for s in data)


def test_ws_filtra_los_que_tienen_error(monkeypatch):
    monkeypatch.setattr(ws_controller, "INTERVAL_SECONDS", 0.01)
    with make_client(monkeypatch, FakeQuantServiceWithError).websocket_connect(
        "/api/v1/ws/screener"
    ) as ws:
        data = ws.receive_json()

    assert len(data) == len(WATCHLIST) - 1
    symbols = {s["symbol"] for s in data}
    assert WATCHLIST[0] not in symbols
    assert all(s["action"] == "WAIT" for s in data)


def test_ws_pasa_el_precio_en_vivo_al_scorer(monkeypatch):
    monkeypatch.setattr(ws_controller, "INTERVAL_SECONDS", 0.01)
    fake = FakeQuantService()
    with make_client(monkeypatch, lambda: fake).websocket_connect(
        "/api/v1/ws/screener"
    ) as ws:
        ws.receive_json()

    assert all(fake.received_live_price[s] == 100.0 for s in WATCHLIST)


def test_ws_usa_el_intervalo_de_la_query(monkeypatch):
    monkeypatch.setattr(ws_controller, "INTERVAL_SECONDS", 0.01)
    fake = FakeQuantService()
    with make_client(monkeypatch, lambda: fake).websocket_connect(
        "/api/v1/ws/screener?interval=1h"
    ) as ws:
        ws.receive_json()

    assert all(fake.received_interval[s] == "1h" for s in WATCHLIST)


def test_ws_intervalo_invalido_cae_a_1d(monkeypatch):
    monkeypatch.setattr(ws_controller, "INTERVAL_SECONDS", 0.01)
    fake = FakeQuantService()
    with make_client(monkeypatch, lambda: fake).websocket_connect(
        "/api/v1/ws/screener?interval=foo"
    ) as ws:
        ws.receive_json()

    assert all(fake.received_interval[s] == "1d" for s in WATCHLIST)
