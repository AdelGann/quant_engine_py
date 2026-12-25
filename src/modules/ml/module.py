"""Módulo ML (equivale a un @Module de NestJS)."""
from src.core.module import Module

from .controllers.controller import router as ml_controller
from .providers.providers import get_ml_service


class MlModule(Module):
    controllers = [ml_controller]
    providers = [get_ml_service]
