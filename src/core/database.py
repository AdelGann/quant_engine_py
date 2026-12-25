# src/core/database.py
from prisma import Prisma

prisma_client = Prisma()


async def get_db() -> Prisma:
    return prisma_client
