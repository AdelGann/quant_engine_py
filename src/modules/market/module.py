"""Módulo Market (equivale a un @Module de NestJS)."""
from src.core.module import Module

from .controllers.controller import router as market_controller
from .providers.providers import get_market_service


class MarketModule(Module):
    controllers = [market_controller]
    providers = [get_market_service]
