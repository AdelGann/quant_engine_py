"""Configuración del servicio interno Quant/ML."""
from os import environ

from dotenv import load_dotenv

load_dotenv()


class Settings:
    api_prefix: str = environ.get("V1_PREFIX", "/api/v1")


settings = Settings()
