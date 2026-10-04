"""Unit tests for src/workers/tasks/driver_post_save.py.

Strategy:
- Pure mock/patch testing — no real DB, no real Redis, no external services.
- The Celery task entry points (`run_compliance_scan`, `relink_fmcsa_inspections`)
  call `run_async(coro)`, so we patch `run_async` to capture the coroutine.
- The async private helpers (`_run_compliance_scan`, `_relink_fmcsa_inspections`)
  are tested directly by patching the core service functions and the DB context
  manager.

Test groups:
- TestRunComplianceScanTask      — run_compliance_scan() Celery entry point
- TestRelinkFmcsaInspectionsTask — relink_fmcsa_inspections() Celery entry point
- TestRunComplianceScanAsync     — _run_compliance_scan() internal async logic
- TestRelinkFmcsaInspectionsAsync — _relink_fmcsa_inspections() internal async logic
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_db():
    """Create a MagicMock DB session with async commit/rollback."""
    mock_db = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.rollback = AsyncMock()
    return mock_db


def _async_db_ctx(mock_db):
    """Return an async context manager that yields mock_db."""

    @asynccontextmanager
    async def _ctx():
        yield mock_db

    return _ctx


# ---------------------------------------------------------------------------
# TestRunComplianceScanTask
# ---------------------------------------------------------------------------


class TestRunComplianceScanTask:
    """Tests for run_compliance_scan() Celery task entry point."""

    def test_calls_run_async_with_coroutine(self):
        """Entry point must call run_async with a coroutine for the given client_id."""
        with patch("src.workers.tasks.driver_post_save.run_async") as mock_run_async:
            from src.workers.tasks.driver_post_save import run_compliance_scan

            run_compliance_scan(client_id=42)

            mock_run_async.assert_called_once()
            # The argument must be a coroutine (not just any callable)
            coro_arg = mock_run_async.call_args[0][0]
            import inspect

            assert inspect.iscoroutine(coro_arg)
            coro_arg.close()  # clean up unawaited coroutine

    def test_task_name(self):
        """Celery task must be registered under the canonical name."""
        from src.workers.tasks.driver_post_save import run_compliance_scan

        assert (
            run_compliance_scan.name
            == "src.workers.tasks.driver_post_save.run_compliance_scan"
        )

    def test_task_name_is_the_one_fleetmule_core_enqueues(self):
        """fleetmule-core enqueues this scan by name from the chat tools that
        file documents (ENG-928). A name that drifts here is accepted by the
        broker and never run, with nothing raised on either side."""
        from fleetmule_core.workers import dispatch

        from src.workers.tasks.driver_post_save import run_compliance_scan

        enqueued = getattr(dispatch, "COMPLIANCE_SCAN_TASK_NAME", None)
        if enqueued is None:
            pytest.skip("the pinned fleetmule-core enqueues no compliance scan")
        assert run_compliance_scan.name == enqueued

    def test_task_max_retries(self):
        """Task must be configured with max_retries=2."""
        from src.workers.tasks.driver_post_save import run_compliance_scan

        assert run_compliance_scan.max_retries == 2


# ---------------------------------------------------------------------------
# TestRelinkFmcsaInspectionsTask
# ---------------------------------------------------------------------------


class TestRelinkFmcsaInspectionsTask:
    """Tests for relink_fmcsa_inspections() Celery task entry point."""

    def test_calls_run_async_with_coroutine(self):
        """Entry point must call run_async with a coroutine for the given client_id."""
        with patch("src.workers.tasks.driver_post_save.run_async") as mock_run_async:
            from src.workers.tasks.driver_post_save import relink_fmcsa_inspections

            relink_fmcsa_inspections(client_id=7)

            mock_run_async.assert_called_once()
            coro_arg = mock_run_async.call_args[0][0]
            import inspect

            assert inspect.iscoroutine(coro_arg)
            coro_arg.close()

    def test_task_name(self):
        """Celery task must be registered under the canonical name."""
        from src.workers.tasks.driver_post_save import relink_fmcsa_inspections

        assert (
            relink_fmcsa_inspections.name
            == "src.workers.tasks.driver_post_save.relink_fmcsa_inspections"
        )

    def test_task_max_retries(self):
        """Task must be configured with max_retries=2."""
        from src.workers.tasks.driver_post_save import relink_fmcsa_inspections

        assert relink_fmcsa_inspections.max_retries == 2


# ---------------------------------------------------------------------------
# TestRunComplianceScanAsync
# ---------------------------------------------------------------------------


class TestRunComplianceScanAsync:
    """Tests for _run_compliance_scan() internal async helper."""

    async def test_calls_generate_client_alerts_with_correct_args(self):
        """Alternative: patch at the point-of-import inside the coroutine."""
        mock_db = _make_mock_db()
        mock_generate = AsyncMock(return_value={"generated": 2, "updated": 1})

        # The helper does `from fleetmule_core.services import compliance_service`
        # then calls `compliance_service.generate_client_alerts(client_id, db)`.
        # We patch the attribute on the already-imported module object.
        import fleetmule_core.services.compliance_service as cs_mod

        with patch(
            "src.workers.tasks.driver_post_save.get_async_db",
            new=_async_db_ctx(mock_db),
        ):
            with patch.object(cs_mod, "generate_client_alerts", mock_generate):
                from src.workers.tasks.driver_post_save import _run_compliance_scan

                await _run_compliance_scan(client_id=55)

        mock_generate.assert_awaited_once_with(55, mock_db)

    async def test_logs_start_and_complete(self):
        """Must emit compliance_scan_bg_start and compliance_scan_bg_complete log events."""
        mock_db = _make_mock_db()
        mock_generate = AsyncMock(return_value={})

        import fleetmule_core.services.compliance_service as cs_mod

        with patch(
            "src.workers.tasks.driver_post_save.get_async_db",
            new=_async_db_ctx(mock_db),
        ):
            with patch.object(cs_mod, "generate_client_alerts", mock_generate):
                with patch("src.workers.tasks.driver_post_save.logger") as mock_logger:
                    from src.workers.tasks.driver_post_save import _run_compliance_scan

                    await _run_compliance_scan(client_id=10)

        calls = [c[0][0] for c in mock_logger.info.call_args_list]
        assert "compliance_scan_bg_start" in calls
        assert "compliance_scan_bg_complete" in calls


# ---------------------------------------------------------------------------
# TestRelinkFmcsaInspectionsAsync
# ---------------------------------------------------------------------------


class TestRelinkFmcsaInspectionsAsync:
    """Tests for _relink_fmcsa_inspections() internal async helper."""

    async def test_calls_link_inspections_for_client_with_correct_args(self):
        """Must call fleet_service.link_inspections_for_client(db, client_id=...)."""
        mock_db = _make_mock_db()
        mock_link = AsyncMock(return_value={"driver_linked": 3, "vehicle_linked": 1})

        import fleetmule_core.services.fleet_service as fs_mod

        with patch(
            "src.workers.tasks.driver_post_save.get_async_db",
            new=_async_db_ctx(mock_db),
        ):
            with patch.object(fs_mod, "link_inspections_for_client", mock_link):
                from src.workers.tasks.driver_post_save import (
                    _relink_fmcsa_inspections,
                )

                await _relink_fmcsa_inspections(client_id=77)

        mock_link.assert_awaited_once_with(mock_db, client_id=77)

    async def test_logs_start_and_complete(self):
        """Must emit inspection_relink_bg_start and inspection_relink_bg_complete log events."""
        mock_db = _make_mock_db()
        mock_link = AsyncMock(return_value={})

        import fleetmule_core.services.fleet_service as fs_mod

        with patch(
            "src.workers.tasks.driver_post_save.get_async_db",
            new=_async_db_ctx(mock_db),
        ):
            with patch.object(fs_mod, "link_inspections_for_client", mock_link):
                with patch("src.workers.tasks.driver_post_save.logger") as mock_logger:
                    from src.workers.tasks.driver_post_save import (
                        _relink_fmcsa_inspections,
                    )

                    await _relink_fmcsa_inspections(client_id=33)

        calls = [c[0][0] for c in mock_logger.info.call_args_list]
        assert "inspection_relink_bg_start" in calls
        assert "inspection_relink_bg_complete" in calls
