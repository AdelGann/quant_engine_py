"""Configuración global (equivalente al ConfigService de NestJS)."""
from os import environ

from dotenv import load_dotenv

load_dotenv()


class Settings:
    api_prefix: str = environ.get("V1_PREFIX", "/api/v1")
    cors_origins: list[str] = [
        o.strip()
        for o in environ.get("CORS_ORIGINS", "http://localhost:3000").split(",")
        if o.strip()
    ]


settings = Settings()
