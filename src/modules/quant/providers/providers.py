"""Providers del módulo Quant (inyección de dependencias)."""
from fastapi import Depends
from prisma import Prisma

from src.core.database import get_db

from ..services.service import QuantService


def get_quant_service(db: Prisma = Depends(get_db)) -> QuantService:
    return QuantService(db)
