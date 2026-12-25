"""Módulo Quant (equivale a un @Module de NestJS)."""
from src.core.module import Module

from .controllers.controller import router as quant_controller
from .controllers.ws_controller import router as ws_controller
from .providers.providers import get_quant_service


class QuantModule(Module):
    controllers = [quant_controller, ws_controller]
    providers = [get_quant_service]
