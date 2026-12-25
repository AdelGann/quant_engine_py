"""Servicio del módulo Auth (solo la clase; la DI va en providers.py)."""
from __future__ import annotations

from fastapi import HTTPException
from prisma import Prisma

from ..domain import security


class AuthService:
    def __init__(self, db: Prisma):
        self.db = db

    async def register(self, name: str, email: str, password: str):
        email = email.strip().lower()
        if await self.db.user.find_unique(where={"email": email}):
            raise HTTPException(status_code=409, detail="El correo ya está registrado")
        return await self.db.user.create(
            data={
                "name": (name or "").strip() or email.split("@")[0],
                "email": email,
                "passwordHash": security.hash_password(password),
            }
        )

    async def login(self, email: str, password: str):
        email = email.strip().lower()
        user = await self.db.user.find_unique(where={"email": email})
        if (
            not user
            or not user.passwordHash
            or not security.verify_password(password, user.passwordHash)
        ):
            raise HTTPException(status_code=401, detail="Credenciales inválidas")
        return user

    async def ensure_user(
        self, email: str, name: str, password: str, role: str = "user"
    ):
        """Crea el usuario si no existe (o actualiza su rol). Útil para el admin de dev."""
        email = email.strip().lower()
        existing = await self.db.user.find_unique(where={"email": email})
        if existing:
            if existing.role != role:
                return await self.db.user.update(
                    where={"id": existing.id}, data={"role": role}
                )
            return existing
        return await self.db.user.create(
            data={
                "name": (name or "").strip() or email.split("@")[0],
                "email": email,
                "passwordHash": security.hash_password(password),
                "role": role,
            }
        )

    async def get_by_id(self, user_id: int):
        return await self.db.user.find_unique(where={"id": user_id})

    async def get_or_create_google_user(
        self, google_id: str, email: str, name: str | None = None, picture: str | None = None
    ):
        user = await self.db.user.find_unique(where={"googleId": google_id})
        if user:
            return user
        email = email.strip().lower()
        user = await self.db.user.find_unique(where={"email": email})
        if user:
            data = {"googleId": google_id}
            if picture:
                data["avatarUrl"] = picture
            return await self.db.user.update(where={"id": user.id}, data=data)
        return await self.db.user.create(
            data={
                "email": email,
                "name": (name or email.split("@")[0]),
                "googleId": google_id,
                "avatarUrl": picture,
            }
        )
