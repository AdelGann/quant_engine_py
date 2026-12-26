"""Providers del módulo ML (inyección de dependencias)."""
from fastapi import Depends
from prisma import Prisma

from src.core.database import get_db

from ..services.service import MlService


def get_ml_service(db: Prisma = Depends(get_db)) -> MlService:
    return MlService(db)
