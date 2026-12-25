"""Mini framework de módulos al estilo NestJS.

Un `Module` agrupa `controllers` (routers) y `providers` (dependencias).
El bootstrap (main.py) registra cada módulo con el prefix global.
"""
from fastapi import APIRouter


class Module:
    controllers: list[APIRouter] = []
    providers: list = []

    @classmethod
    def router(cls) -> APIRouter:
        r = APIRouter()
        for controller in cls.controllers:
            r.include_router(controller)
        return r
