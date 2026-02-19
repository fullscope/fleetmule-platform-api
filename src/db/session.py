from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import settings


engine = create_async_engine(settings.DATABASE_URL, **settings.DB_ENGINE_OPTIONS)

AsyncSessionPool = async_sessionmaker(
    bind=engine, class_=AsyncSession, expire_on_commit=False
)


async def get_db():
    async with AsyncSessionPool() as async_session:
        yield async_session


async def init_db():
    from .models import User

    async with engine.begin() as conn:
        # TODO: Implement Alembic service
        await conn.run_sync(SQLModel.metadata.create_all)


async def drop_db():
    raise RuntimeError("Can't drop_all due to initial mode")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
