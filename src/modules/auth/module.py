"""Módulo Auth (equivale a un @Module de NestJS)."""
from src.core.module import Module

from .controllers.controller import router as auth_controller
from .providers.providers import get_auth_service


class AuthModule(Module):
    controllers = [auth_controller]
    providers = [get_auth_service]
