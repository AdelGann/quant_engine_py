"""Configuración del módulo Auth (JWT y Google OAuth)."""
from os import environ

from dotenv import load_dotenv

load_dotenv()

JWT_SECRET = environ.get("JWT_SECRET", "dev-secret-cambia-esto")
TOKEN_TTL_HOURS = int(environ.get("TOKEN_TTL_HOURS", "168"))  # 7 días

GOOGLE_CLIENT_ID = environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = environ.get("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = environ.get(
    "GOOGLE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/google/callback"
)
FRONTEND_URL = environ.get("FRONTEND_URL", "http://localhost:3000")

APP_ENV = environ.get("APP_ENV", "dev")

# Credenciales del admin de desarrollo (solo se usan si APP_ENV != "production")
DEV_ADMIN_EMAIL = environ.get("DEV_ADMIN_EMAIL", "admin@meridian.dev")
DEV_ADMIN_PASSWORD = environ.get("DEV_ADMIN_PASSWORD", "admin123")
DEV_ADMIN_NAME = environ.get("DEV_ADMIN_NAME", "Admin")
