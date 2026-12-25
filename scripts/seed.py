import asyncio

from prisma import Prisma

from src.modules.market.service import MarketService

SYMBOLS = ["SOLUSDT", "ETHUSDT", "LINKUSDT", "AVAXUSDT", "BTCUSDT", "BNBUSDT"]
INTERVALS = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]


async def main():
    db = Prisma()
    await db.connect()
    svc = MarketService(db)
    for sym in SYMBOLS:
        for interval in INTERVALS:
            n = await svc.fetch_and_store(sym, interval, limit=300)
            print(f"{sym} {interval}: {n} velas")
    await db.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
