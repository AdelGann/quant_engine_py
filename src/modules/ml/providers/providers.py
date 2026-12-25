"""Providers del módulo ML (inyección de dependencias)."""
from ..services.service import MlService


def get_ml_service() -> MlService:
    return MlService()
