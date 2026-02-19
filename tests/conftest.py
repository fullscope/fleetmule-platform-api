# tests/conftest.py
import os

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    create_async_engine,
)
from sqlmodel import SQLModel

from src.db import get_db
from src.main import app
from src.settings import Settings, get_settings


@pytest.fixture(scope="session")
def test_settings():
    old_env = dict(os.environ)

    os.environ["APP_ENV"] = "test"
    os.environ["APP_DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
    os.environ["APP_DEBUG"] = "false"

    get_settings.cache_clear()

    settings = get_settings()

    yield settings

    os.environ.clear()
    os.environ.update(old_env)
    get_settings.cache_clear()


@pytest_asyncio.fixture(scope="session")
async def engine(test_settings: Settings):
    """Create the engine once for the entire test session."""
    engine = create_async_engine(
        test_settings.DATABASE_URL, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def db(engine: AsyncEngine):
    """Provides a transactional scope for each test."""
    async with engine.connect() as connection:
        transaction = await connection.begin()

        async_session = AsyncSession(
            bind=connection,
            expire_on_commit=False,
        )

        yield async_session

        await async_session.close()
        await transaction.rollback()


@pytest_asyncio.fixture(scope="function")
async def client(db: AsyncSession):
    """
    Async Test client with DB override.
    'db' is the AsyncSession from your previous fixture.
    """

    async def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture
def sample_user():
    """Reusable test data."""
    return {"email": "test@example.com", "password": "testpass123"}


# **Test structure:**
# ```
# tests/
# ├── conftest.py           # Shared fixtures
# ├── test_settings.py      # Test settings loading
# ├── unit/
# │   ├── __init__.py
# │   ├── test_models.py
# │   └── test_utils.py
# ├── integration/
# │   ├── __init__.py
# │   ├── test_api.py
# │   └── test_database.py
# └── e2e/
#     ├── __init__.py
#     └── test_workflows.py
