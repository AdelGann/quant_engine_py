"""Providers del módulo Market (inyección de dependencias)."""
from fastapi import Depends
from prisma import Prisma

from src.core.database import get_db

from ..services.service import MarketService


def get_market_service(db: Prisma = Depends(get_db)) -> MarketService:
    return MarketService(db)
