import asyncio
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import settings

_worker_loop: asyncio.AbstractEventLoop | None = None


def run_async(coro):
    """Run an async coroutine on a persistent worker event loop.

    Reuses a single event loop across tasks so that async resources
    (httpx clients inside pydantic_ai, etc.) don't break between calls.
    """
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        _worker_loop = asyncio.new_event_loop()
    return _worker_loop.run_until_complete(coro)


@asynccontextmanager
async def get_async_db():
    """Create a fresh engine + session per task to avoid stale event loop issues."""
    opts = {
        k: v
        for k, v in settings.DB_ENGINE_OPTIONS.items()
        if k
        not in (
            "pool_size",
            "max_overflow",
            "pool_pre_ping",
            "pool_recycle",
            "pool_timeout",
        )
    }
    engine = create_async_engine(
        settings.DATABASE_URL,
        **opts,
        poolclass=NullPool,
    )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    await engine.dispose()


@asynccontextmanager
async def get_async_db_with_factory():
    """Like ``get_async_db`` but also yields a session factory.

    Yields ``(session, session_factory)`` — use when downstream code
    (e.g. ``UcEventDispatcher``) needs to create its own sessions.
    """
    from sqlalchemy.ext.asyncio import async_sessionmaker

    opts = {
        k: v
        for k, v in settings.DB_ENGINE_OPTIONS.items()
        if k
        not in (
            "pool_size",
            "max_overflow",
            "pool_pre_ping",
            "pool_recycle",
            "pool_timeout",
        )
    }
    engine = create_async_engine(
        settings.DATABASE_URL,
        **opts,
        poolclass=NullPool,
    )
    factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )
    try:
        async with factory() as session:
            yield session, factory
    finally:
        await engine.dispose()
