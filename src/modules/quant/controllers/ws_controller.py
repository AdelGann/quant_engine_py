"""WebSocket del screener: empuja los scores en tiempo real (con precio en vivo)."""

import asyncio

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from src.modules.market.providers.providers import get_market_service
from src.modules.market.services.service import MarketService

from ..config.config import INTERVALS, WATCHLIST
from ..providers.providers import get_quant_service
from ..services.service import QuantService

router = APIRouter(prefix="/ws", tags=["WS"])

INTERVAL_SECONDS = 5


@router.websocket("/screener")
async def screener_ws(
    websocket: WebSocket,
    service: QuantService = Depends(get_quant_service),
    market: MarketService = Depends(get_market_service),
):
    await websocket.accept()
    interval = websocket.query_params.get("interval", "1d")
    if interval not in INTERVALS:
        interval = "1d"

    try:
        while True:
            prices = await asyncio.to_thread(market.fetch_prices, WATCHLIST)

            scores = []
            for symbol in WATCHLIST:
                s = await service.compute_score(
                    symbol, interval=interval, live_price=prices.get(symbol)
                )
                if not s.get("error"):
                    scores.append(s)

            await websocket.send_json(scores)
            await asyncio.sleep(INTERVAL_SECONDS)
    except WebSocketDisconnect:
        pass
