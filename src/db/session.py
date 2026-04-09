from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import settings

engine = create_async_engine(settings.DATABASE_URL, **settings.DB_ENGINE_OPTIONS)

AsyncSessionPool = async_sessionmaker(
    bind=engine, class_=AsyncSession, expire_on_commit=False
)


async def get_db():
    # In-process MCP note: we deliberately do NOT reuse the chat request's
    # AsyncSession here, even when set_inproc_identity() has bound one.
    #
    # The chat SSE path owns its own session and may hold an open cursor
    # while streaming tokens.  asyncpg allows only ONE operation on a
    # connection at a time, so sharing the session across the chat stream
    # AND in-proc MCP tool calls deterministically raises
    #     InterfaceError: cannot perform operation: another operation is in progress
    # as soon as the orchestrator issues its first tool call.
    #
    # Each MCP tool call is a logically independent unit-of-work (read or
    # write), so it gets its own fresh pool session here — identical to
    # any real HTTP request.  Identity binding (the *user* part of
    # set_inproc_identity()) still short-circuits JWT auth in
    # get_current_user(), which is all that path actually needs from the
    # ContextVar.
    async with AsyncSessionPool() as async_session:
        yield async_session


async def init_db():
    """
    Verify database connectivity. Schema management is handled
    exclusively by Alembic — no create_all here.
    """
    async with engine.begin() as conn:
        await conn.execute(text("SELECT 1"))


async def drop_db():
    raise RuntimeError("Can't drop_all due to initial mode")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
