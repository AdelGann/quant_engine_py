"""Configuración global (equivalente al ConfigService de NestJS)."""
from os import environ

from dotenv import load_dotenv

load_dotenv()


class Settings:
    api_prefix: str = environ.get("V1_PREFIX", "/api/v1")
    cors_origins: list[str] = ["http://localhost:3000"]


settings = Settings()
