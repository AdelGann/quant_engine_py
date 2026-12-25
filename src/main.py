# src/main.py — bootstrap (equivale a main.ts + AppModule de NestJS)
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.config import settings
from src.core.database import prisma_client
from src.modules.auth.config import config as auth_config
from src.modules.auth.module import AuthModule
from src.modules.auth.services.service import AuthService
from src.modules.market.module import MarketModule
from src.modules.ml.module import MlModule
from src.modules.quant.module import QuantModule

# AppModule: lista de módulos registrados en la app
MODULES = [MarketModule, QuantModule, MlModule, AuthModule]


@asynccontextmanager
async def lifespan(app: FastAPI):
    await prisma_client.connect()
    if auth_config.APP_ENV != "production":
        try:
            await AuthService(prisma_client).ensure_user(
                auth_config.DEV_ADMIN_EMAIL,
                auth_config.DEV_ADMIN_NAME,
                auth_config.DEV_ADMIN_PASSWORD,
                role="admin",
            )
        except Exception:
            pass
    yield
    await prisma_client.disconnect()


app = FastAPI(title="Meridian API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for module in MODULES:
    app.include_router(module.router(), prefix=settings.api_prefix)
