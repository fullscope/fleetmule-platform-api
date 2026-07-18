import asyncio
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import settings

_worker_loop: asyncio.AbstractEventLoop | None = None

# Pool options that must be stripped when using NullPool (no connection pooling).
_POOL_ONLY_OPTIONS = frozenset(
    {
        "pool_size",
        "max_overflow",
        "pool_pre_ping",
        "pool_recycle",
        "pool_timeout",
    }
)


def run_async(coro):
    """Run an async coroutine on a persistent worker event loop.

    Reuses a single event loop across tasks so that async resources
    (httpx clients inside pydantic_ai, etc.) don't break between calls.

    Falls back to a fresh loop when the current loop is already running
    (happens on Windows where Celery's solo pool uses a ProactorEventLoop
    that may retain a ``running=True`` state from I/O callbacks).

    The coroutine is wrapped in a ``Task`` (instead of being handed directly
    to ``run_until_complete``) so that an interruption originating *outside*
    the coroutine — e.g. ``celery.exceptions.SoftTimeLimitExceeded`` raised
    into this sync frame by Celery's soft-timeout signal handler — can be
    cleanly cancelled. Without this, the shared loop kept the interrupted
    coroutine scheduled: it would resume executing piggy-backed on the next
    unrelated ``run_async()`` call (observed in production as document
    processing continuing 20+ minutes after its run had already been marked
    ``timeout``). A normal exception raised *by* the coroutine itself marks
    the task done before ``run_until_complete`` re-raises it, so it takes the
    ``task.done()`` branch below and is simply propagated — no cancellation
    needed, preserving existing behavior.
    """
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed() or _worker_loop.is_running():
        _worker_loop = asyncio.new_event_loop()
    loop = _worker_loop
    task = loop.create_task(coro)
    try:
        return loop.run_until_complete(task)
    except BaseException:
        if not task.done():
            # The exception interrupted the loop itself, not the coroutine
            # (e.g. SoftTimeLimitExceeded). Cancel and drain the task so
            # nothing stays scheduled on the shared loop.
            task.cancel()
            try:
                loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
            except Exception:
                # Never let a failing drain (e.g. a broken loop) mask the
                # original interruption we're about to re-raise.
                pass
        raise


def _create_worker_engine():
    """Create a NullPool async engine for Celery worker tasks.

    Strips pool-specific options from ``DB_ENGINE_OPTIONS`` since
    ``NullPool`` doesn't use them, then creates a fresh engine.
    """
    opts = {
        k: v
        for k, v in settings.DB_ENGINE_OPTIONS.items()
        if k not in _POOL_ONLY_OPTIONS
    }
    return create_async_engine(
        settings.DATABASE_URL,
        **opts,
        poolclass=NullPool,
    )


@asynccontextmanager
async def get_async_db():
    """Create a fresh engine + session per task to avoid stale event loop issues."""
    engine = _create_worker_engine()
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

    engine = _create_worker_engine()
    factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )
    try:
        async with factory() as session:
            yield session, factory
    finally:
        await engine.dispose()
