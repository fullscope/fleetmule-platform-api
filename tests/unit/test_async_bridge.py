"""
Unit tests for src/workers/async_bridge.py.

Covers run_async loop lifecycle, _create_worker_engine pool-option stripping,
get_async_db session yielding, and get_async_db_with_factory session+factory
yielding.
"""

from unittest.mock import MagicMock, patch

import pytest

import src.workers.async_bridge as bridge


@pytest.fixture(autouse=True)
def _reset_worker_loop():
    """Restore _worker_loop to its original value after each test."""
    old = bridge._worker_loop
    yield
    bridge._worker_loop = old


class TestRunAsync:
    """Tests for the run_async helper."""

    def test_run_async_creates_loop_and_executes(self):
        """When _worker_loop is None a new loop is created and the coroutine runs."""
        bridge._worker_loop = None

        async def dummy():
            return 42

        result = bridge.run_async(dummy())
        assert result == 42
        assert bridge._worker_loop is not None
        assert not bridge._worker_loop.is_closed()

    def test_run_async_reuses_existing_loop(self):
        """A second call reuses the same loop instance."""
        bridge._worker_loop = None

        async def dummy():
            return 1

        bridge.run_async(dummy())
        first_loop = bridge._worker_loop

        bridge.run_async(dummy())
        assert bridge._worker_loop is first_loop

    def test_run_async_replaces_closed_loop(self):
        """When the existing loop is closed a fresh one is created."""
        bridge._worker_loop = None

        async def dummy():
            return 1

        bridge.run_async(dummy())
        old_loop = bridge._worker_loop
        old_loop.close()

        bridge.run_async(dummy())
        assert bridge._worker_loop is not old_loop
        assert not bridge._worker_loop.is_closed()

    def test_run_async_propagates_coroutine_result(self):
        """run_async returns whatever the coroutine returns."""
        bridge._worker_loop = None

        async def square(x):
            return x * x

        assert bridge.run_async(square(7)) == 49


class TestCreateWorkerEngine:
    """Tests for _create_worker_engine."""

    def test_create_worker_engine_strips_pool_options(self):
        """Pool-specific options are excluded; non-pool options are forwarded."""
        mock_settings = MagicMock()
        mock_settings.DATABASE_URL = "sqlite+aiosqlite:///:memory:"
        mock_settings.DB_ENGINE_OPTIONS = {
            "pool_size": 5,
            "max_overflow": 10,
            "pool_pre_ping": True,
            "pool_recycle": 3600,
            "pool_timeout": 30,
            "echo": True,
        }

        with (
            patch("src.workers.async_bridge.settings", mock_settings),
            patch("src.workers.async_bridge.create_async_engine") as mock_create,
        ):
            bridge._create_worker_engine()

        assert mock_create.called
        call_kwargs = mock_create.call_args.kwargs

        # Non-pool option must be forwarded.
        assert call_kwargs.get("echo") is True

        # All pool-only options must be stripped.
        for pool_key in (
            "pool_size",
            "max_overflow",
            "pool_pre_ping",
            "pool_recycle",
            "pool_timeout",
        ):
            assert pool_key not in call_kwargs, f"Expected {pool_key!r} to be stripped"

    def test_create_worker_engine_passes_null_pool(self):
        """NullPool is always passed as poolclass."""
        from sqlalchemy.pool import NullPool

        mock_settings = MagicMock()
        mock_settings.DATABASE_URL = "sqlite+aiosqlite:///:memory:"
        mock_settings.DB_ENGINE_OPTIONS = {}

        with (
            patch("src.workers.async_bridge.settings", mock_settings),
            patch("src.workers.async_bridge.create_async_engine") as mock_create,
        ):
            bridge._create_worker_engine()

        assert mock_create.call_args.kwargs.get("poolclass") is NullPool

    def test_create_worker_engine_with_empty_options(self):
        """Works correctly when DB_ENGINE_OPTIONS is empty."""
        mock_settings = MagicMock()
        mock_settings.DATABASE_URL = "sqlite+aiosqlite:///:memory:"
        mock_settings.DB_ENGINE_OPTIONS = {}

        with (
            patch("src.workers.async_bridge.settings", mock_settings),
            patch("src.workers.async_bridge.create_async_engine") as mock_create,
        ):
            bridge._create_worker_engine()

        assert mock_create.called


class TestWorkerEngineKeepsBoundValuesOutOfErrors:
    """A failed statement's error text carries the SQL, not its values."""

    async def test_a_secret_bound_to_a_failing_statement_is_not_in_the_error(self):
        from sqlalchemy import text
        from sqlalchemy.exc import DBAPIError

        from src.settings import get_settings

        assert get_settings().DB_ENGINE_OPTIONS["hide_parameters"] is True
        engine = bridge._create_worker_engine()
        try:
            async with engine.connect() as conn:
                with pytest.raises(DBAPIError) as exc:
                    await conn.execute(
                        text("INSERT INTO no_such_table (password) VALUES (:pw)"),
                        {"pw": "PORTAL-PASSWORD-1"},
                    )
        finally:
            await engine.dispose()
        assert "no_such_table" in str(exc.value)
        assert "PORTAL-PASSWORD-1" not in str(exc.value)


class TestGetAsyncDb:
    """Tests for the get_async_db context manager."""

    async def test_get_async_db_yields_session(self):
        """get_async_db yields a working AsyncSession."""
        from sqlalchemy.ext.asyncio import create_async_engine as real_create
        from sqlmodel.ext.asyncio.session import AsyncSession

        test_engine = real_create("sqlite+aiosqlite:///:memory:")
        with patch(
            "src.workers.async_bridge._create_worker_engine", return_value=test_engine
        ):
            async with bridge.get_async_db() as session:
                assert isinstance(session, AsyncSession)

    async def test_get_async_db_disposes_engine_after_use(self):
        """Engine dispose is called after the context manager exits."""
        from unittest.mock import AsyncMock

        from sqlalchemy.ext.asyncio import AsyncEngine
        from sqlalchemy.ext.asyncio import create_async_engine as real_create

        test_engine = real_create("sqlite+aiosqlite:///:memory:")
        with (
            patch(
                "src.workers.async_bridge._create_worker_engine",
                return_value=test_engine,
            ),
            patch.object(
                AsyncEngine, "dispose", new_callable=AsyncMock
            ) as mock_dispose,
        ):
            async with bridge.get_async_db() as session:
                assert session is not None

        mock_dispose.assert_called_once()


class TestGetAsyncDbWithFactory:
    """Tests for the get_async_db_with_factory context manager."""

    async def test_get_async_db_with_factory_yields_session_and_factory(self):
        """get_async_db_with_factory yields (session, async_sessionmaker)."""
        from sqlalchemy.ext.asyncio import async_sessionmaker
        from sqlalchemy.ext.asyncio import create_async_engine as real_create
        from sqlmodel.ext.asyncio.session import AsyncSession

        test_engine = real_create("sqlite+aiosqlite:///:memory:")
        with patch(
            "src.workers.async_bridge._create_worker_engine", return_value=test_engine
        ):
            async with bridge.get_async_db_with_factory() as (session, factory):
                assert isinstance(session, AsyncSession)
                assert isinstance(factory, async_sessionmaker)

    async def test_get_async_db_with_factory_disposes_engine_after_use(self):
        """Engine dispose is called even when the body raises."""
        from unittest.mock import AsyncMock

        from sqlalchemy.ext.asyncio import AsyncEngine
        from sqlalchemy.ext.asyncio import create_async_engine as real_create

        test_engine = real_create("sqlite+aiosqlite:///:memory:")
        with (
            patch(
                "src.workers.async_bridge._create_worker_engine",
                return_value=test_engine,
            ),
            patch.object(
                AsyncEngine, "dispose", new_callable=AsyncMock
            ) as mock_dispose,
        ):
            with pytest.raises(RuntimeError):
                async with bridge.get_async_db_with_factory() as (session, factory):
                    raise RuntimeError("simulated failure")

        mock_dispose.assert_called_once()

    async def test_get_async_db_with_factory_factory_creates_new_sessions(self):
        """The yielded factory can be used to create additional sessions."""
        from sqlalchemy.ext.asyncio import create_async_engine as real_create
        from sqlmodel.ext.asyncio.session import AsyncSession

        test_engine = real_create("sqlite+aiosqlite:///:memory:")
        with patch(
            "src.workers.async_bridge._create_worker_engine", return_value=test_engine
        ):
            async with bridge.get_async_db_with_factory() as (session, factory):
                async with factory() as extra_session:
                    assert isinstance(extra_session, AsyncSession)
                    assert extra_session is not session
