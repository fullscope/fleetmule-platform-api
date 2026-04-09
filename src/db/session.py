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
    # In-process MCP short-circuit: when set_inproc_identity() has been
    # entered in the calling chain, yield the injected session directly
    # without opening a new pool connection.  Do NOT close it — the caller
    # (ChatService) owns the session lifecycle.
    from src.api.deps import _inproc_identity  # noqa: PLC0415

    inproc = _inproc_identity.get()
    if inproc is not None:
        _user, db = inproc
        yield db
        return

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
