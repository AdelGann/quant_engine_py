"""Providers del módulo Auth (inyección de dependencias)."""
from fastapi import Depends
from prisma import Prisma

from src.core.database import get_db

from ..services.service import AuthService


def get_auth_service(db: Prisma = Depends(get_db)) -> AuthService:
    return AuthService(db)
