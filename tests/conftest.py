# tests/conftest.py
import os
from datetime import timedelta

import pytest
import pytest_asyncio
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.rbac.seed import seed_rbac_v2
from fleetmule_core.services import user_service
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    create_async_engine,
)
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from src.bootstrap.rbac_service import sync_user_role
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.settings import Settings, get_settings


async def _seed_legacy_roles_once(session: AsyncSession) -> None:
    """Seed the legacy ``roles`` table with system role keys.

    RBV2.7: ``seed_rbac_v2`` only populates the new system_roles/carrier_roles
    tables.  Several src/ endpoints and the ``sync_user_role`` helper still read
    from the legacy ``roles`` / ``user_role_assignments`` junction tables
    (e.g. admin_bot.py and client_users.py).  Seeding the legacy table at
    session scope ensures ``sync_user_role`` can populate junction entries for
    the test fixtures (admin_user, super_admin_user, etc.).
    """
    from fleetmule_core.models.rbac import Role
    from sqlmodel import select

    existing_result = await session.exec(select(Role.key))
    existing_keys: set[str] = set(existing_result.all())

    # Seed both the 4 new system roles AND the legacy UserRole values so that
    # sync_user_role and the various junction-reading endpoints all work.
    all_keys = {v.value for v in UserRole} | {"user"}
    for key in all_keys:
        if key not in existing_keys:
            session.add(
                Role(
                    key=key,
                    name=key.replace("_", " ").title(),
                    description=f"Role {key}",
                    is_system=True,
                )
            )
    await session.commit()


@pytest.fixture(scope="session")
def test_settings():
    old_env = dict(os.environ)

    os.environ["APP_ENV"] = "test"
    os.environ["APP_DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
    os.environ["APP_DEBUG"] = "false"
    os.environ["APP_DEBUG_MOCK_EMAIL_SERVICE"] = "true"
    os.environ["APP_DEBUG_MOCK_SMS_SERVICE"] = "true"
    # Use a proper 32-byte test secret key to avoid JWT warnings
    os.environ["APP_SECRET_KEY"] = (
        "test-secret-key-32-bytes-minimum-length-1234567890abcdef"
    )

    get_settings.cache_clear()

    settings = get_settings()

    yield settings

    os.environ.clear()
    os.environ.update(old_env)
    get_settings.cache_clear()


@pytest.fixture(scope="function", autouse=True)
def mock_get_settings(test_settings):
    """Patch get_settings() globally so all code uses test settings"""
    import fleetmule_core.integrations.email.base

    import src.core.security
    import src.settings

    original_get_settings = src.settings.get_settings
    original_email_settings = fleetmule_core.integrations.email.base.settings

    # Patch all modules that capture get_settings() at import time
    src.settings.get_settings = lambda: test_settings
    src.core.security.settings = test_settings
    fleetmule_core.integrations.email.base.settings = test_settings

    yield

    # Restore originals
    src.settings.get_settings = original_get_settings
    src.core.security.settings = original_get_settings()
    fleetmule_core.integrations.email.base.settings = original_email_settings


@pytest_asyncio.fixture(scope="session")
async def engine(test_settings: Settings):
    """Create the engine once for the entire test session."""
    engine = create_async_engine(
        test_settings.DATABASE_URL, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    # Seed RBAC v2 two-tier data (system roles, carrier roles, permissions)
    # once for the session so that admin_user / super_admin_user fixtures
    # can add junction entries.  Runs OUTSIDE the per-test transaction so
    # the seeded data persists.
    async with AsyncSession(bind=engine, expire_on_commit=False) as seed_session:
        await seed_rbac_v2(seed_session)

    # Seed the legacy ``roles`` table with all known role keys so that
    # ``sync_user_role`` (called by admin_user / super_admin_user fixtures)
    # can write the junction entries expected by src/ endpoints that still
    # read from user_role_assignments (admin_bot.py, client_users.py, etc.).
    async with AsyncSession(bind=engine, expire_on_commit=False) as legacy_session:
        await _seed_legacy_roles_once(legacy_session)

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
    return {"email": "test@example.com", "first_name": "Test"}


@pytest_asyncio.fixture
async def test_user(db: AsyncSession):
    """Create a test user for authentication tests"""
    user = User(
        email="testuser@example.com",
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("test_password_123"),
        role=UserRole.manager,
        is_active=True,
    )
    await user.save(db)
    return user


@pytest_asyncio.fixture
async def admin_user(db: AsyncSession):
    """Create a test admin user with a junction role assignment (DP.7b)."""
    admin = User(
        email="admin@example.com",
        first_name="Admin",
        last_name="User",
        hashed_password=get_password_hash("admin_password_123"),
        role=UserRole.admin,
        is_active=True,
    )
    await admin.save(db)
    # DP.7b: also assign via junction so admin checks work.
    await sync_user_role(db, admin.id, "admin")
    return admin


@pytest_asyncio.fixture
async def super_admin_user(db: AsyncSession):
    """Create a test super admin user with a junction role assignment (DP.7b)."""
    super_admin = User(
        email="superadmin@example.com",
        first_name="Super",
        last_name="Admin",
        hashed_password=get_password_hash("super_admin_123"),
        role=UserRole.super_admin,
        is_active=True,
    )
    await super_admin.save(db)
    # DP.7b: also assign via junction so super_admin checks work.
    await sync_user_role(db, super_admin.id, "super_admin")
    return super_admin


@pytest.fixture
def test_token(test_user) -> str:
    """Generate a valid JWT token for test user"""
    from src.core.security import create_access_token

    return create_access_token(subject=test_user.id, expires_delta=timedelta(hours=24))


@pytest.fixture
def admin_token(admin_user) -> str:
    """Generate a valid JWT token for admin user"""
    from src.core.security import create_access_token

    return create_access_token(subject=admin_user.id, expires_delta=timedelta(hours=24))


@pytest.fixture
def super_admin_token(super_admin_user) -> str:
    """Generate a valid JWT token for super admin user"""
    from src.core.security import create_access_token

    return create_access_token(
        subject=super_admin_user.id, expires_delta=timedelta(hours=24)
    )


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
