"""Tests de autenticación: hash, JWT y endpoints (con servicio fake)."""
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.modules.auth.controllers.controller import router as auth_router
from src.modules.auth.domain import security
from src.modules.auth.providers.providers import get_auth_service


class FakeAuthService:
    def __init__(self):
        self.users = {}
        self.next_id = 1
        self._by_id = {}

    async def register(self, name, email, password):
        email = email.strip().lower()
        if email in self.users:
            raise HTTPException(status_code=409, detail="El correo ya está registrado")
        u = SimpleNamespace(
            id=self.next_id,
            email=email,
            name=name,
            passwordHash=security.hash_password(password),
            avatarUrl=None,
            role="user",
        )
        self.users[email] = u
        self._by_id[u.id] = u
        self.next_id += 1
        return u

    async def ensure_user(self, email, name, password, role="user"):
        email = email.strip().lower()
        if email in self.users:
            u = self.users[email]
            u.role = role
            return u
        u = await self.register(name, email, password)
        u.role = role
        return u

    async def login(self, email, password):
        u = self.users.get(email.strip().lower())
        if not u or not security.verify_password(password, u.passwordHash):
            raise HTTPException(status_code=401, detail="Credenciales inválidas")
        return u

    async def get_by_id(self, user_id):
        return self._by_id.get(user_id)


def make_client():
    app = FastAPI()
    app.include_router(auth_router, prefix="/api/v1")
    fake = FakeAuthService()
    app.dependency_overrides[get_auth_service] = lambda: fake
    return TestClient(app)


def test_register_devuelve_token_y_usuario():
    r = make_client().post(
        "/api/v1/auth/register",
        json={"name": "Ana", "email": "ana@example.com", "password": "secret123"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["access_token"]
    assert data["user"]["email"] == "ana@example.com"
    assert data["user"]["name"] == "Ana"


def test_register_email_duplicado_da_409():
    c = make_client()
    payload = {"name": "Ana", "email": "ana@example.com", "password": "secret123"}
    assert c.post("/api/v1/auth/register", json=payload).status_code == 200
    assert c.post("/api/v1/auth/register", json=payload).status_code == 409


def test_login_ok_y_password_incorrecta():
    c = make_client()
    c.post(
        "/api/v1/auth/register",
        json={"name": "Ana", "email": "ana@example.com", "password": "secret123"},
    )
    ok = c.post(
        "/api/v1/auth/login", json={"email": "ana@example.com", "password": "secret123"}
    )
    assert ok.status_code == 200
    assert ok.json()["user"]["name"] == "Ana"

    bad = c.post(
        "/api/v1/auth/login", json={"email": "ana@example.com", "password": "wrong"}
    )
    assert bad.status_code == 401


def test_me_con_y_sin_token():
    c = make_client()
    reg = c.post(
        "/api/v1/auth/register",
        json={"name": "Ana", "email": "ana@example.com", "password": "secret123"},
    ).json()
    token = reg["access_token"]

    con = c.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert con.status_code == 200
    assert con.json()["email"] == "ana@example.com"

    sin = c.get("/api/v1/auth/me")
    assert sin.status_code == 401

    malo = c.get("/api/v1/auth/me", headers={"Authorization": "Bearer basura"})
    assert malo.status_code == 401


def test_google_sin_configurar_da_503():
    r = make_client().get("/api/v1/auth/google", follow_redirects=False)
    assert r.status_code == 503


def test_auth_config_expone_google_enabled():
    r = make_client().get("/api/v1/auth/config")
    assert r.status_code == 200
    data = r.json()
    assert "google_enabled" in data
    assert "dev_login_enabled" in data


def test_dev_login_devuelve_admin():
    c = make_client()
    r = c.post("/api/v1/auth/dev-login")
    assert r.status_code == 200
    data = r.json()
    assert data["user"]["role"] == "admin"
    assert data["access_token"]

    me = c.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {data['access_token']}"},
    )
    assert me.status_code == 200
    assert me.json()["role"] == "admin"


def test_hash_password_verifica():
    h = security.hash_password("secret123")
    assert security.verify_password("secret123", h)
    assert not security.verify_password("otra", h)


def test_jwt_ida_y_vuelta_y_manipulacion():
    token = security.create_access_token({"sub": "7"}, "secreto", 1)
    payload = security.decode_access_token(token, "secreto")
    assert payload is not None and payload["sub"] == "7"
    assert security.decode_access_token(token, "otro-secreto") is None
    assert security.decode_access_token(token + "x", "secreto") is None
