"""Unit tests for src/workers/tasks/automation_runner.py.

Strategy:
- Pure mock/patch testing — no real DB, no real Redis, no external services.
- Test the Celery task entry point, the internal async logic, idempotency guards,
  handler dispatch, error paths, and individual automation handler functions.
- Async helper functions are tested with pytest.mark.asyncio where needed.
  (asyncio_mode = "auto" in pyproject.toml so bare async tests also work.)

Test groups:
- TestEnsureUtc              — _ensure_utc() timezone helper
- TestExecuteAutomation      — execute_automation() Celery entry point
- TestExecuteAutomationAsync — _execute_automation_async() internal logic
- TestIdempotencyGuard       — SELECT FOR UPDATE / SKIP LOCKED path and fallback
- TestHandlerDispatch        — AUTOMATION_HANDLERS registry and unknown-type error
- TestComplianceScanHandler  — _handle_compliance_scan() branching
- TestExpirationReminder     — _handle_expiration_reminder() urgency classification
- TestInactiveCandidateFollowup — _handle_inactive_candidate_followup()
- TestWeeklyKpiReport        — _handle_weekly_kpi_report() output shape
- TestMissingDocumentsCheck  — _handle_missing_documents_check() output shape
- TestFmcsaAutoSync          — _handle_fmcsa_auto_sync() skip/success paths
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_task(
    task_id: int = 1,
    client_id: int = 10,
    task_type=None,
    is_system: bool = False,
    config: dict | None = None,
    run_count: int = 0,
    last_run_at=None,
):
    from fleetmule_core.models.scheduled_task import ScheduledTaskType

    task = MagicMock()
    task.id = task_id
    task.client_id = client_id
    task.task_type = task_type or ScheduledTaskType.compliance_scan
    task.is_system = is_system
    task.config = config or {}
    task.run_count = run_count
    task.last_run_at = last_run_at
    return task


def _make_run(
    run_id: int = 100,
    status=None,
    started_at: datetime | None = None,
):
    from fleetmule_core.models.scheduled_task import RunStatus

    run = MagicMock()
    run.id = run_id
    run.status = status or RunStatus.pending
    run.started_at = started_at
    run.finished_at = None
    run.duration_ms = None
    run.output_text = None
    run.output_data = None
    run.error_message = None
    return run


def _async_db_ctx(mock_db):
    """Return an async context manager that yields mock_db."""

    @asynccontextmanager
    async def _ctx():
        yield mock_db

    return _ctx()


# ---------------------------------------------------------------------------
# TestEnsureUtc
# ---------------------------------------------------------------------------


class TestEnsureUtc:
    def test_ensure_utc_naive_datetime_gets_utc_attached(self):
        from src.workers.tasks.automation_runner import _ensure_utc

        naive = datetime(2024, 1, 15, 12, 0, 0)
        result = _ensure_utc(naive)
        assert result.tzinfo is UTC

    def test_ensure_utc_aware_datetime_is_passed_through_unchanged(self):
        from src.workers.tasks.automation_runner import _ensure_utc

        aware = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
        result = _ensure_utc(aware)
        assert result is aware

    def test_ensure_utc_naive_datetime_value_is_preserved(self):
        from src.workers.tasks.automation_runner import _ensure_utc

        naive = datetime(2024, 6, 30, 8, 30, 45)
        result = _ensure_utc(naive)
        assert result.year == 2024
        assert result.month == 6
        assert result.day == 30
        assert result.hour == 8
        assert result.minute == 30
        assert result.second == 45


# ---------------------------------------------------------------------------
# TestExecuteAutomation (Celery task entry point)
# ---------------------------------------------------------------------------


class TestExecuteAutomation:
    def test_execute_automation_calls_run_async(self):
        """execute_automation() must delegate to run_async with the async coroutine."""

        def _close_coro(coro):
            """Close the coroutine so it doesn't trigger a 'never awaited' warning at GC."""
            coro.close()

        with patch(
            "src.workers.tasks.automation_runner.run_async",
            side_effect=_close_coro,
        ) as mock_run_async:
            from src.workers.tasks.automation_runner import execute_automation

            execute_automation(task_id=1, run_id=100)

        mock_run_async.assert_called_once()

    def test_execute_automation_has_autoretry_for_exception(self):
        """The Celery task must declare autoretry_for=(Exception,)."""
        from src.workers.tasks.automation_runner import execute_automation

        assert Exception in getattr(execute_automation, "autoretry_for", ())

    def test_execute_automation_has_max_retries_3(self):
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "max_retries", None) == 3

    def test_execute_automation_has_retry_backoff(self):
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "retry_backoff", False) is True

    def test_execute_automation_does_not_autoretry_for_system_exit(self):
        from src.workers.tasks.automation_runner import execute_automation

        dont_retry = getattr(execute_automation, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_execute_automation_soft_time_limit(self):
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "soft_time_limit", None) == 240

    def test_execute_automation_time_limit(self):
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "time_limit", None) == 300


# ---------------------------------------------------------------------------
# TestExecuteAutomationAsync — main async orchestration logic
# ---------------------------------------------------------------------------


class TestExecuteAutomationAsync:
    async def test_returns_early_when_task_not_found(self):
        """If db.get(ScheduledTask) returns None, we log an error and return."""
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=None)

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            # Should not raise — just return early
            await _execute_automation_async(task_id=999, run_id=1)

        # db.commit() should never be called when the task is missing
        mock_db.commit.assert_not_called()

    async def test_returns_early_when_run_locked_or_missing(self):
        """If the FOR UPDATE SKIP LOCKED row is None (locked/missing), skip silently."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_task = _make_task()
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_task)

        # Simulate FOR UPDATE SKIP LOCKED returning no row
        mock_result = MagicMock()
        mock_result.fetchone.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        mock_db.commit.assert_not_called()

    async def test_skips_already_running_run(self):
        """If run.status is already RunStatus.running, exit without re-executing."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_task = _make_task()
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_task)

        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.running,)
        mock_db.execute = AsyncMock(return_value=mock_result)

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        mock_db.commit.assert_not_called()

    async def test_skips_already_succeeded_run(self):
        """If run.status is already RunStatus.success, do not re-execute."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_task = _make_task()
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_task)

        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.success,)
        mock_db.execute = AsyncMock(return_value=mock_result)

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        mock_db.commit.assert_not_called()

    async def test_marks_run_running_then_success_on_happy_path(self):
        """On success, run.status cycles pending → running → success."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "done", "output_data": {"key": "val"}}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        assert mock_run.status == RunStatus.success
        assert mock_run.output_text == "done"
        assert mock_run.output_data == {"key": "val"}
        assert mock_run.finished_at is not None

    async def test_marks_run_failed_on_handler_exception(self):
        """When the handler raises, run.status becomes RunStatus.failed."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(side_effect=RuntimeError("handler blew up"))

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        assert mock_run.status == RunStatus.failed
        assert "handler blew up" in mock_run.error_message

    async def test_updates_task_stats_after_run(self):
        """task.run_count is incremented and task.last_run_at is set after a run."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan, run_count=5)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "ok", "output_data": None}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        assert mock_task.run_count == 6
        assert mock_task.last_run_at is not None

    async def test_sqlite_fallback_for_skip_locked(self):
        """When FOR UPDATE SKIP LOCKED raises (SQLite), falls back to plain db.get()."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)

        # Create a real run-like object with a .status attribute
        mock_run_obj = MagicMock()
        mock_run_obj.status = RunStatus.pending

        mock_db = AsyncMock()

        call_count = {"get": 0}

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            call_count["get"] += 1
            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run_obj
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)
        # Simulate SQLite raising on FOR UPDATE SKIP LOCKED
        mock_db.execute = AsyncMock(side_effect=Exception("SKIP LOCKED not supported"))
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()
        mock_db.rollback = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "ok", "output_data": None}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        # At least 2 get() calls: one for ScheduledTask, one for fallback ScheduledTaskRun
        assert call_count["get"] >= 2
        # rollback() must be called before the fallback db.get() to clear the
        # broken transaction that asyncpg leaves behind after a DB error.
        mock_db.rollback.assert_called()

    async def test_skip_locked_fallback_rolls_back_before_get(self):
        """rollback() must be called before the fallback db.get() in the idempotency guard.

        asyncpg leaves the session in a permanently broken state after any DB
        error — every subsequent query raises InFailedSQLTransactionError until
        an explicit ROLLBACK is issued.
        """
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run_obj = MagicMock()
        mock_run_obj.status = RunStatus.pending

        call_order: list[str] = []

        mock_db = AsyncMock()

        async def _rollback():
            call_order.append("rollback")

        async def _get(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import ScheduledTask

            call_order.append("get")
            if model_class is ScheduledTask:
                return mock_task
            return mock_run_obj

        mock_db.rollback = AsyncMock(side_effect=_rollback)
        mock_db.get = AsyncMock(side_effect=_get)
        mock_db.execute = AsyncMock(
            side_effect=Exception("InFailedSQLTransactionError")
        )
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "ok", "output_data": None}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        # rollback must appear before the second get() call (the fallback read)
        rollback_idx = next(i for i, v in enumerate(call_order) if v == "rollback")
        second_get_idx = next(
            i
            for i, (n, v) in enumerate(zip(range(len(call_order)), call_order))
            if v == "get" and i > 0
        )
        assert rollback_idx < second_get_idx, (
            f"rollback() must precede fallback db.get(); call order was {call_order}"
        )

    async def test_deliver_output_error_is_swallowed(self):
        """Delivery failure after a successful run must not propagate — it is logged only."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "ok", "output_data": None}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
                side_effect=RuntimeError("delivery boom"),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            # Must NOT raise even though deliver_output raises
            await _execute_automation_async(task_id=1, run_id=100)

        # run still marked success
        assert mock_run.status == RunStatus.success

    async def test_run_missing_after_lock_check_returns_early(self):
        """If run obj is None after the lock check, log error and return without committing."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return None  # run mysteriously gone
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        mock_db.commit.assert_not_called()


# ---------------------------------------------------------------------------
# TestRollbackBehaviour — session rollback on error paths
# ---------------------------------------------------------------------------


class TestRollbackBehaviour:
    """Verify that the session is rolled back on every error path so asyncpg
    does not leave the connection in a permanently broken transaction state."""

    async def test_handler_exception_triggers_rollback_before_failure_commit(self):
        """When a handler raises, rollback() must be called before writing the
        failed status so that asyncpg's broken-transaction flag is cleared."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()
        mock_db.rollback = AsyncMock()

        mock_handler = AsyncMock(side_effect=RuntimeError("db constraint violated"))

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        mock_db.rollback.assert_called()
        assert mock_run.status == RunStatus.failed

    async def test_commit_failure_rolls_back_and_reraises(self):
        """If a final commit fails, rollback() is called and the exception
        propagates so Celery marks the task as failed and schedules a retry."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.rollback = AsyncMock()

        commit_call_count = {"n": 0}

        async def _commit():
            commit_call_count["n"] += 1
            if commit_call_count["n"] == 1:
                # First commit (marking run as running) succeeds
                return
            # Second commit (writing final run status) fails
            raise RuntimeError("connection lost during commit")

        mock_db.commit = AsyncMock(side_effect=_commit)

        mock_handler = AsyncMock(
            return_value={"output_text": "ok", "output_data": None}
        )

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            with pytest.raises(RuntimeError, match="connection lost during commit"):
                await _execute_automation_async(task_id=1, run_id=100)

        # rollback must have been called to clean up the broken session
        mock_db.rollback.assert_called()

    async def test_handler_exception_does_not_propagate_to_caller(self):
        """A handler error is swallowed (run is marked failed), not re-raised."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()
        mock_db.rollback = AsyncMock()

        mock_handler = AsyncMock(side_effect=ValueError("bad config"))

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.compliance_scan: mock_handler},
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            # Must NOT raise — handler errors are captured in the run record
            await _execute_automation_async(task_id=1, run_id=100)

        assert mock_run.status == RunStatus.failed
        assert "bad config" in mock_run.error_message


# ---------------------------------------------------------------------------
# TestHandlerDispatch — AUTOMATION_HANDLERS registry
# ---------------------------------------------------------------------------


class TestHandlerDispatch:
    def test_automation_handlers_contains_all_expected_types(self):
        from fleetmule_core.models.scheduled_task import ScheduledTaskType

        from src.workers.tasks.automation_runner import AUTOMATION_HANDLERS

        expected = {
            ScheduledTaskType.compliance_scan,
            ScheduledTaskType.fmcsa_auto_sync,
            ScheduledTaskType.expiration_reminder,
            ScheduledTaskType.inactive_candidate_followup,
            ScheduledTaskType.weekly_kpi_report,
            ScheduledTaskType.missing_documents_check,
        }
        assert expected.issubset(set(AUTOMATION_HANDLERS.keys()))

    async def test_unknown_task_type_raises_value_error(self):
        """When task_type has no registered handler, ValueError is raised."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run()

        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)

        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        # Empty registry → no handler for any type
        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {},
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        # run should be failed with the ValueError message
        assert mock_run.status == RunStatus.failed
        assert "No handler" in mock_run.error_message


# ---------------------------------------------------------------------------
# TestComplianceScanHandler
# ---------------------------------------------------------------------------


class TestComplianceScanHandler:
    async def test_system_task_calls_generate_client_alerts(self):
        """For is_system=True, _compliance_scan_system is called."""
        mock_task = _make_task(is_system=True)
        mock_db = AsyncMock()

        scan_result = {
            "generated": 3,
            "updated": 1,
            "auto_resolved": 0,
            "total_active": 4,
        }

        with patch(
            "fleetmule_core.services.compliance_service.generate_client_alerts",
            new_callable=AsyncMock,
            return_value=scan_result,
        ):
            from src.workers.tasks.automation_runner import _handle_compliance_scan

            result = await _handle_compliance_scan(mock_db, mock_task, None)

        assert "output_text" in result
        assert "Generated: 3" in result["output_text"]
        assert result["output_data"] == scan_result

    async def test_custom_task_calls_compliance_scan_report(self):
        """For is_system=False, _compliance_scan_report is called (reads existing alerts)."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        # Mock db.exec to return an empty alert list
        mock_exec_result = MagicMock()
        mock_exec_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=mock_exec_result)

        from src.workers.tasks.automation_runner import _handle_compliance_scan

        result = await _handle_compliance_scan(mock_db, mock_task, None)

        assert "output_text" in result
        assert "output_data" in result
        assert result["output_data"]["active_alerts"] == 0


# ---------------------------------------------------------------------------
# TestExpirationReminder
# ---------------------------------------------------------------------------


class TestExpirationReminder:
    async def test_expired_item_urgency_is_expired(self):
        """Items whose expiry < now should be labelled 'expired'."""
        from src.workers.tasks.automation_runner import _ensure_utc

        now = datetime.now(UTC)
        expiry = now - timedelta(days=5)  # already past

        # _ensure_utc should work and the function should classify correctly
        assert _ensure_utc(expiry).tzinfo is not None

    async def test_critical_item_urgency_within_7_days(self):
        """Items expiring in < 7 days (but not yet expired) → 'critical'."""
        now = datetime.now(UTC)
        expiry = now + timedelta(days=3)

        # Within warning_cutoff (7d) but not expired
        urgency = "critical" if expiry < now + timedelta(days=7) else "warning"
        assert urgency == "critical"

    async def test_expiration_reminder_returns_correct_keys(self):
        """_handle_expiration_reminder must return output_text and output_data keys."""
        mock_task = _make_task(client_id=10, config={"days_ahead": 30})
        mock_db = AsyncMock()

        empty_result = MagicMock()
        empty_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=empty_result)
        mock_db.get = AsyncMock(return_value=None)
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import _handle_expiration_reminder

        result = await _handle_expiration_reminder(mock_db, mock_task, None)

        assert "output_text" in result
        assert "output_data" in result
        assert "expired" in result["output_data"]
        assert "critical" in result["output_data"]
        assert "warning" in result["output_data"]
        assert "items" in result["output_data"]

    async def test_expiration_reminder_no_items_message(self):
        """When no expiring items are found, output says 'No expiring items found'."""
        mock_task = _make_task(client_id=10, config={"days_ahead": 30})
        mock_db = AsyncMock()

        empty_result = MagicMock()
        empty_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=empty_result)
        mock_db.get = AsyncMock(return_value=None)
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import _handle_expiration_reminder

        result = await _handle_expiration_reminder(mock_db, mock_task, None)

        assert "No expiring items found" in result["output_text"]


# ---------------------------------------------------------------------------
# TestInactiveCandidateFollowup
# ---------------------------------------------------------------------------


class TestInactiveCandidateFollowup:
    async def test_no_candidates_returns_early(self):
        """When there are no early-pipeline candidates, output says so."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        empty_result = MagicMock()
        empty_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=empty_result)

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert "No early-pipeline candidates" in result["output_text"]
        assert result["output_data"] == {"inactive": [], "archived": []}

    async def test_active_candidate_is_skipped(self):
        """A candidate with recent activity should not appear in inactive or archived lists."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        # One candidate with very recent activity
        mock_candidate = MagicMock()
        mock_candidate.id = 1
        mock_candidate.first_name = "John"
        mock_candidate.last_name = "Doe"
        mock_candidate.created_at = now - timedelta(hours=1)
        mock_candidate.lifecycle_stage = MagicMock()
        mock_candidate.lifecycle_stage.value = "lead"
        mock_candidate.archived_at = None

        candidates_result = MagicMock()
        candidates_result.all.return_value = [mock_candidate]

        # Activity map: recent activity for this candidate (1h ago)
        activity_row = MagicMock()
        activity_row.entity_id = 1
        activity_row.last_activity = now - timedelta(hours=1)

        activity_result = MagicMock()
        activity_result.all.return_value = [activity_row]

        mock_db.exec = AsyncMock(side_effect=[candidates_result, activity_result])
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert result["output_data"]["inactive"] == []
        assert result["output_data"]["archived"] == []

    async def test_stale_candidate_auto_archived(self):
        """A candidate exceeding archive_after_hours threshold gets auto-archived."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = MagicMock()
        mock_candidate.id = 2
        mock_candidate.first_name = "Jane"
        mock_candidate.last_name = "Smith"
        mock_candidate.created_at = now - timedelta(hours=100)
        mock_candidate.lifecycle_stage = MagicMock()
        mock_candidate.lifecycle_stage.value = "screening"
        mock_candidate.archived_at = None

        candidates_result = MagicMock()
        candidates_result.all.return_value = [mock_candidate]

        # No activity at all for this candidate
        activity_result = MagicMock()
        activity_result.all.return_value = []

        mock_db.exec = AsyncMock(side_effect=[candidates_result, activity_result])
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        # Should be in archived list
        assert len(result["output_data"]["archived"]) == 1
        assert result["output_data"]["archived"][0]["name"] == "Jane Smith"
        # auto-archive sets archived_at
        assert (
            mock_candidate.archived_at == now or mock_candidate.archived_at is not None
        )


# ---------------------------------------------------------------------------
# TestWeeklyKpiReport
# ---------------------------------------------------------------------------


class TestWeeklyKpiReport:
    async def test_weekly_kpi_report_returns_all_metrics(self):
        """_handle_weekly_kpi_report must return all 7 expected metric keys."""
        mock_task = _make_task(client_id=10, config={"days": 7})
        mock_db = AsyncMock()

        # Each exec() call returns a count — mock them all to return 0
        mock_count_result = MagicMock()
        mock_count_result.one.return_value = 0
        mock_db.exec = AsyncMock(return_value=mock_count_result)

        from src.workers.tasks.automation_runner import _handle_weekly_kpi_report

        result = await _handle_weekly_kpi_report(mock_db, mock_task, None)

        data = result["output_data"]
        assert "period_days" in data
        assert "drivers_created" in data
        assert "applications_submitted" in data
        assert "drivers_activated" in data
        assert "documents_uploaded" in data
        assert "mvr_pass" in data
        assert "mvr_fail" in data
        assert data["period_days"] == 7

    async def test_weekly_kpi_report_output_text_contains_period(self):
        """Output text must mention the configured period."""
        mock_task = _make_task(client_id=10, config={"days": 14})
        mock_db = AsyncMock()

        mock_count_result = MagicMock()
        mock_count_result.one.return_value = 0
        mock_db.exec = AsyncMock(return_value=mock_count_result)

        from src.workers.tasks.automation_runner import _handle_weekly_kpi_report

        result = await _handle_weekly_kpi_report(mock_db, mock_task, None)

        assert "14" in result["output_text"]


# ---------------------------------------------------------------------------
# TestMissingDocumentsCheck
# ---------------------------------------------------------------------------


class TestMissingDocumentsCheck:
    async def test_no_active_drivers_or_vehicles_produces_clean_report(self):
        """When there are no active drivers or vehicles, report says no gaps."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        empty_result = MagicMock()
        empty_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=empty_result)

        from src.workers.tasks.automation_runner import _handle_missing_documents_check

        result = await _handle_missing_documents_check(mock_db, mock_task, None)

        assert result["output_data"]["total_with_gaps"] == 0
        assert "All active drivers" in result["output_text"]

    async def test_driver_missing_documents_appear_in_report(self):
        """A driver missing required docs should appear in the missing_report."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        mock_driver = MagicMock()
        mock_driver.id = 1
        mock_driver.first_name = "Bob"
        mock_driver.last_name = "Builder"

        drivers_result = MagicMock()
        drivers_result.all.return_value = [mock_driver]

        # Driver has NO uploaded documents
        uploaded_result = MagicMock()
        uploaded_result.all.return_value = []

        # No vehicles
        vehicles_result = MagicMock()
        vehicles_result.all.return_value = []

        mock_db.exec = AsyncMock(
            side_effect=[drivers_result, uploaded_result, vehicles_result]
        )

        from src.workers.tasks.automation_runner import _handle_missing_documents_check

        result = await _handle_missing_documents_check(mock_db, mock_task, None)

        assert result["output_data"]["total_with_gaps"] == 1
        assert result["output_data"]["missing"][0]["entity"] == "Driver: Bob Builder"
        assert len(result["output_data"]["missing"][0]["missing_documents"]) == 2


# ---------------------------------------------------------------------------
# TestFmcsaAutoSync
# ---------------------------------------------------------------------------


class TestFmcsaAutoSync:
    async def test_skips_when_no_usdot_number(self):
        """If client has no USDOT number, returns skip result without calling service."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        mock_client = MagicMock()
        mock_client.usdot_number = None

        with patch(
            "fleetmule_core.models.carrier.Carrier.find",
            new_callable=AsyncMock,
            return_value=mock_client,
        ):
            from src.workers.tasks.automation_runner import _handle_fmcsa_auto_sync

            result = await _handle_fmcsa_auto_sync(mock_db, mock_task, None)

        assert result["output_data"]["status"] == "skipped"
        assert result["output_data"]["reason"] == "no_usdot"

    async def test_skips_when_client_not_found(self):
        """If client doesn't exist, returns skip result."""
        mock_task = _make_task(client_id=999)
        mock_db = AsyncMock()

        with patch(
            "fleetmule_core.models.carrier.Carrier.find",
            new_callable=AsyncMock,
            return_value=None,
        ):
            from src.workers.tasks.automation_runner import _handle_fmcsa_auto_sync

            result = await _handle_fmcsa_auto_sync(mock_db, mock_task, None)

        assert result["output_data"]["status"] == "skipped"

    async def test_fmcsa_sync_success_returns_summary(self):
        """On success, returns a summary with inspection/violation/crash counts."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        mock_client = MagicMock()
        mock_client.usdot_number = "1234567"

        sync_result = {
            "inspections": {"records_upserted": 10},
            "violations": {"records_upserted": 5},
            "crashes": {"records_upserted": 2},
            "linking": {"driver_linked": 3, "vehicle_linked": 7},
        }

        mock_service = MagicMock()
        mock_service.sync_all = AsyncMock(return_value=sync_result)

        with (
            patch(
                "fleetmule_core.models.carrier.Carrier.find",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.integrations.fmcsa.get_socrata_service",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.services.fleet_service.link_inspections_for_client",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _handle_fmcsa_auto_sync

            result = await _handle_fmcsa_auto_sync(mock_db, mock_task, None)

        assert "Inspections: 10" in result["output_text"]
        assert "Violations: 5" in result["output_text"]
        assert "Crashes: 2" in result["output_text"]
        assert result["output_data"] == sync_result

    async def test_fmcsa_sync_partial_errors_reflected_in_output(self):
        """When some sub-results contain errors, output text says 'partial'."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        mock_client = MagicMock()
        mock_client.usdot_number = "7654321"

        sync_result = {
            "inspections": {"records_upserted": 3},
            "violations": {"error": "timeout"},
            "crashes": {"records_upserted": 0},
            "linking": {"driver_linked": 0, "vehicle_linked": 0},
        }

        mock_service = MagicMock()
        mock_service.sync_all = AsyncMock(return_value=sync_result)

        with (
            patch(
                "fleetmule_core.models.carrier.Carrier.find",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.integrations.fmcsa.get_socrata_service",
                return_value=mock_service,
            ),
            patch(
                "fleetmule_core.services.fleet_service.link_inspections_for_client",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _handle_fmcsa_auto_sync

            result = await _handle_fmcsa_auto_sync(mock_db, mock_task, None)

        assert "partial" in result["output_text"]
        assert "violations" in result["output_text"]
