"""Servicio interno Quant/ML (Fase 1 + Fase 2).

La API pública de producto (auth, market, noticias, proxy) vive en NestJS (`../api`).
Este proceso escucha en 127.0.0.1:8001 y solo expone `/api/v1/quant/*` + `/api/v1/ws/screener`.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.config import settings
from src.core.database import prisma_client
from src.modules.quant.module import QuantModule


@asynccontextmanager
async def lifespan(app: FastAPI):
    await prisma_client.connect()
    yield
    await prisma_client.disconnect()


app = FastAPI(title="Meridian Quant/ML Engine", lifespan=lifespan)
app.include_router(QuantModule.router(), prefix=settings.api_prefix)
