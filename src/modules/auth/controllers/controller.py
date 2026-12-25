"""Controller del módulo Auth (registro, login, Google OAuth)."""
from __future__ import annotations

import asyncio
import secrets
from urllib.parse import quote, urlencode

import requests
from fastapi import APIRouter, Cookie, Depends, Header, HTTPException
from fastapi.responses import RedirectResponse

from ..config.config import (
    APP_ENV,
    DEV_ADMIN_EMAIL,
    DEV_ADMIN_NAME,
    DEV_ADMIN_PASSWORD,
    FRONTEND_URL,
    GOOGLE_CLIENT_ID,
    GOOGLE_CLIENT_SECRET,
    GOOGLE_REDIRECT_URI,
    JWT_SECRET,
    TOKEN_TTL_HOURS,
)
from ..domain import security
from ..dto.dto import AuthResponse, LoginRequest, RegisterRequest, UserOut
from ..providers.providers import get_auth_service
from ..services.service import AuthService

router = APIRouter(prefix="/auth", tags=["Auth"])


def _to_user_out(user) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        name=user.name,
        avatarUrl=user.avatarUrl,
        role=getattr(user, "role", "user"),
    )


def _issue_token(user) -> str:
    return security.create_access_token(
        {"sub": str(user.id), "email": user.email}, JWT_SECRET, TOKEN_TTL_HOURS
    )


async def get_current_user(
    authorization: str | None = Header(default=None),
    service: AuthService = Depends(get_auth_service),
):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="No autenticado")
    token = authorization.split(" ", 1)[1]
    payload = security.decode_access_token(token, JWT_SECRET)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=401, detail="Token inválido o expirado")
    user = await service.get_by_id(int(payload["sub"]))
    if not user:
        raise HTTPException(status_code=401, detail="Usuario no encontrado")
    return user


@router.post("/register", response_model=AuthResponse)
async def register(body: RegisterRequest, service: AuthService = Depends(get_auth_service)):
    user = await service.register(body.name, body.email, body.password)
    return AuthResponse(access_token=_issue_token(user), user=_to_user_out(user))


@router.post("/login", response_model=AuthResponse)
async def login(body: LoginRequest, service: AuthService = Depends(get_auth_service)):
    user = await service.login(body.email, body.password)
    return AuthResponse(access_token=_issue_token(user), user=_to_user_out(user))


@router.get("/me", response_model=UserOut)
async def me(user=Depends(get_current_user)):
    return _to_user_out(user)


@router.get("/config")
async def auth_config():
    dev = APP_ENV != "production"
    return {
        "google_enabled": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
        "dev_login_enabled": dev,
        "dev_admin_email": DEV_ADMIN_EMAIL if dev else None,
    }


@router.post("/dev-login", response_model=AuthResponse)
async def dev_login(service: AuthService = Depends(get_auth_service)):
    if APP_ENV == "production":
        raise HTTPException(status_code=404, detail="No disponible en producción")
    user = await service.ensure_user(
        DEV_ADMIN_EMAIL, DEV_ADMIN_NAME, DEV_ADMIN_PASSWORD, role="admin"
    )
    return AuthResponse(access_token=_issue_token(user), user=_to_user_out(user))


@router.get("/google")
async def google_login():
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google OAuth no configurado")
    state = secrets.token_urlsafe(24)
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    response = RedirectResponse(
        "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)
    )
    response.set_cookie("oauth_state", state, max_age=600, httponly=True, samesite="lax")
    return response


@router.get("/google/callback")
async def google_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    oauth_state: str | None = Cookie(default=None),
    service: AuthService = Depends(get_auth_service),
):
    if error:
        return RedirectResponse(f"{FRONTEND_URL}/login?error={quote(error)}")
    if not code:
        raise HTTPException(status_code=400, detail="falta code")
    if not oauth_state or not state or not secrets.compare_digest(oauth_state, state):
        raise HTTPException(status_code=400, detail="state inválido")

    token_resp = await asyncio.to_thread(
        requests.post,
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": GOOGLE_REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=15,
    )
    token_resp.raise_for_status()
    access_token = token_resp.json().get("access_token")
    if not access_token:
        raise HTTPException(status_code=400, detail="Google no devolvió access_token")

    info_resp = await asyncio.to_thread(
        requests.get,
        "https://www.googleapis.com/oauth2/v3/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    info_resp.raise_for_status()
    info = info_resp.json()
    email = info.get("email")
    google_id = info.get("sub")
    if not email or not google_id:
        raise HTTPException(status_code=400, detail="Perfil de Google incompleto")

    user = await service.get_or_create_google_user(
        google_id, email, info.get("name"), info.get("picture")
    )
    token = _issue_token(user)
    response = RedirectResponse(f"{FRONTEND_URL}/auth/callback?token={quote(token)}")
    response.delete_cookie("oauth_state")
    return response
