"""Unit tests for the pev_retry Celery task."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_db():
    """Return a lightweight async context manager that yields a mock session."""
    mock_session = MagicMock()

    @asynccontextmanager
    async def _fake_get_async_db():
        yield mock_session

    return _fake_get_async_db, mock_session


def _patch_reconcile(count: int = 0):
    """Stub the summary-reconcile pass the worker also runs.

    It issues real queries against the session, which these tests mock. What
    they cover is the worker awaiting its two services and logging the result;
    the reconcile itself is covered against a real database in
    ``tests/integration/test_pev_contact_history.py``.
    """
    return patch(
        "src.services.pev_contact_history.reconcile_stale_pev_summaries",
        AsyncMock(return_value=count),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestProcessPevRetries:
    """Tests for _process_pev_retries (the async inner function)."""

    async def test_process_pev_retries_calls_services(self):
        """Both process_retries and process_scheduled_sends must be awaited."""
        fake_get_async_db, mock_session = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(return_value=0)
        mock_pev_service.process_scheduled_sends = AsyncMock(return_value=0)

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            await _process_pev_retries()

        mock_pev_service.process_retries.assert_awaited_once_with(mock_session)
        mock_pev_service.process_scheduled_sends.assert_awaited_once_with(mock_session)

    async def test_process_pev_retries_logs_when_nonzero(self):
        """When retry_count or scheduled_count > 0, logger.info is called."""
        fake_get_async_db, _ = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(return_value=3)
        mock_pev_service.process_scheduled_sends = AsyncMock(return_value=2)

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            patch("src.workers.tasks.pev_retry.logger") as mock_logger,
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            await _process_pev_retries()

        mock_logger.info.assert_called_once_with(
            "pev_followups_processed",
            retry_count=3,
            scheduled_count=2,
            summaries_reconciled=0,
        )

    async def test_process_pev_retries_logs_when_only_retries_nonzero(self):
        """Logger.info is called even when only retry_count is > 0."""
        fake_get_async_db, _ = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(return_value=1)
        mock_pev_service.process_scheduled_sends = AsyncMock(return_value=0)

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            patch("src.workers.tasks.pev_retry.logger") as mock_logger,
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            await _process_pev_retries()

        mock_logger.info.assert_called_once()

    async def test_process_pev_retries_no_log_when_zero(self):
        """When both counts are 0, logger.info must NOT be called."""
        fake_get_async_db, _ = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(return_value=0)
        mock_pev_service.process_scheduled_sends = AsyncMock(return_value=0)

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            patch("src.workers.tasks.pev_retry.logger") as mock_logger,
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            await _process_pev_retries()

        mock_logger.info.assert_not_called()

    async def test_process_pev_retries_propagates_exception(self):
        """An exception from process_retries propagates out of the coroutine.

        Celery's autoretry_for=(Exception,) will catch it at the task boundary;
        the inner async function itself must not swallow it.
        """
        fake_get_async_db, _ = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(
            side_effect=RuntimeError("db connection lost")
        )
        mock_pev_service.process_scheduled_sends = AsyncMock(return_value=0)

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            with pytest.raises(RuntimeError, match="db connection lost"):
                await _process_pev_retries()

    async def test_process_pev_retries_propagates_scheduled_exception(self):
        """An exception from process_scheduled_sends also propagates."""
        fake_get_async_db, _ = _make_mock_db()

        mock_pev_service = MagicMock()
        mock_pev_service.process_retries = AsyncMock(return_value=0)
        mock_pev_service.process_scheduled_sends = AsyncMock(
            side_effect=ValueError("email service down")
        )

        with (
            patch(
                "src.workers.tasks.pev_retry.get_async_db",
                new=fake_get_async_db,
            ),
            patch(
                "fleetmule_core.services.pev_service.pev_service",
                mock_pev_service,
            ),
            _patch_reconcile(),
        ):
            from src.workers.tasks.pev_retry import _process_pev_retries

            with pytest.raises(ValueError, match="email service down"):
                await _process_pev_retries()


class TestProcessPevRetriesTaskConfig:
    """Verify the Celery task decorator attributes on process_pev_retries."""

    def test_has_autoretry_for_exception(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        assert Exception in getattr(process_pev_retries, "autoretry_for", ())

    def test_max_retries_is_three(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        assert getattr(process_pev_retries, "max_retries", None) == 3

    def test_retry_backoff_enabled(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        assert getattr(process_pev_retries, "retry_backoff", False) is True

    def test_system_exit_not_autoretried(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        dont_retry = getattr(process_pev_retries, "dont_autoretry_for", ())
        assert SystemExit in dont_retry

    def test_keyboard_interrupt_not_autoretried(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        dont_retry = getattr(process_pev_retries, "dont_autoretry_for", ())
        assert KeyboardInterrupt in dont_retry
