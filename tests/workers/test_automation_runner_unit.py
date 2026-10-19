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
- TestInactiveCandidateFollowup — _handle_inactive_candidate_followup()
- TestWeeklyKpiReport        — _handle_weekly_kpi_report() output shape
- TestFmcsaAutoSync          — _handle_fmcsa_auto_sync() skip/success paths

_handle_document_ai_backfill() batch/credit/failure paths are covered in
tests/integration/test_automation_document_ai_backfill.py.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.driver import DriverStatus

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


def _make_alert(
    category: str,
    severity: str,
    title: str,
    entity_name: str | None = None,
    due_date: datetime | None = None,
):
    """A lightweight Alert-shaped MagicMock for compliance-scan report tests.

    category/severity are set as plain strings (not enum members) so the
    handler's ``hasattr(x, "value")`` branch falls through to ``str(x)``,
    matching how a raw string column value behaves.
    """
    alert = MagicMock()
    alert.category = category
    alert.severity = severity
    alert.title = title
    alert.entity_name = entity_name
    alert.due_date = due_date
    return alert


def _alerts_exec_result(alerts: list):
    """Mock db.exec() result for the active-alerts query (supports .all())."""
    result = MagicMock()
    result.all.return_value = alerts
    return result


def _prev_run_exec_result(prev_run):
    """Mock db.exec() result for the previous-run query (supports .first())."""
    result = MagicMock()
    result.first.return_value = prev_run
    return result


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

    def test_execute_automation_has_no_autoretry_for_generic_exception(self):
        """The Celery task must NOT autoretry on generic exceptions.

        A retry with the same run_id would hit the idempotency guard
        (status=running) and be silently skipped, leaving the run stuck forever.
        Failures are written to the run record instead; the scheduler creates a
        fresh run on the next poll.
        """
        from src.workers.tasks.automation_runner import execute_automation

        # dont_autoretry_for=(Exception,) combined with max_retries=0 means no
        # retries are issued on generic exceptions.
        dont_retry = getattr(execute_automation, "dont_autoretry_for", ())
        assert Exception in dont_retry

    def test_execute_automation_has_max_retries_0(self):
        """max_retries must be 0 — retries are deliberately disabled."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "max_retries", None) == 0

    def test_execute_automation_acks_late(self):
        """acks_late=True so the message is not acked until the task completes."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "acks_late", False) is True

    def test_execute_automation_reject_on_worker_lost(self):
        """reject_on_worker_lost=True so SIGKILL'd tasks are requeued by the broker."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "reject_on_worker_lost", False) is True

    def test_execute_automation_soft_time_limit(self):
        """1800s per-task override — document_ai_backfill runs take ~1030-1290s
        in production, well past the global 240s default."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "soft_time_limit", None) == 1800

    def test_execute_automation_time_limit(self):
        """2100s per-task override — headroom above the 1800s soft limit."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "time_limit", None) == 2100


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

    async def test_skips_already_running_run_within_zombie_threshold(self):
        """If run.status is running and started_at is recent, skip silently (live worker)."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_task = _make_task()
        # Simulate a run that started only 10 seconds ago (well within the 2400s threshold)
        recent_start = datetime.now(UTC) - timedelta(seconds=10)
        mock_run = _make_run(status=RunStatus.running, started_at=recent_start)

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
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.running,)
        mock_db.execute = AsyncMock(return_value=mock_result)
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

        # No commit — we bailed out without taking over the run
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

    async def test_a_failed_run_started_over_keeps_nothing_of_its_failure(self):
        """A trigger that could not confirm its run was queued closes it failed,
        and a runner can still receive it. Run to success, it carries no
        failure message — which the read schema would show as a failure."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        closed = datetime.now(UTC) - timedelta(minutes=1)
        mock_run = _make_run(status=RunStatus.failed, started_at=closed)
        mock_run.finished_at = closed
        mock_run.duration_ms = 0
        mock_run.error_message = "Couldn't confirm this run was queued."
        statuses: list = []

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

        async def _commit():
            statuses.append(
                (
                    mock_run.status,
                    mock_run.error_message,
                    mock_run.finished_at,
                    mock_run.duration_ms,
                )
            )

        mock_db.get = AsyncMock(side_effect=_get_side_effect)
        mock_row = MagicMock()
        mock_row.fetchone.return_value = (RunStatus.failed,)
        mock_db.execute = AsyncMock(return_value=mock_row)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock(side_effect=_commit)

        with (
            patch(
                "src.workers.tasks.automation_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {
                    ScheduledTaskType.compliance_scan: AsyncMock(
                        return_value={"output_text": "done", "output_data": None}
                    )
                },
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=1, run_id=100)

        # Written running with no finish or message, and ended without one.
        assert (RunStatus.running, None, None, None) in statuses
        assert mock_run.status == RunStatus.success
        assert mock_run.error_message is None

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
        """When FOR UPDATE SKIP LOCKED raises (SQLite), falls back to plain db.get()
        and re-fetches both task and run after rollback clears the broken transaction."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)

        # Create a real run-like object with a .status attribute
        mock_run_obj = MagicMock()
        mock_run_obj.status = RunStatus.pending
        mock_run_obj.started_at = None
        mock_run_obj.finished_at = None
        mock_run_obj.duration_ms = None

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

        # Multiple get() calls: initial ScheduledTask fetch + fallback fetches after rollback
        assert call_count["get"] >= 2
        # rollback() must be called to clear the broken transaction before fallback reads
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
# TestZombieRunReclaim — stuck-run reclaim and re-fetch-after-rollback
# ---------------------------------------------------------------------------


class TestZombieRunReclaim:
    """Tests for the core stuck-run bug fix.

    Root cause: the idempotency guard used the wrong table name, causing
    UndefinedTableError on every Postgres call.  The except branch called
    db.rollback() which expired all ORM objects, then the code accessed
    task.task_type (expired) → MissingGreenlet → second uncaught exception →
    Celery re-delivered with autoretry → idempotency guard saw status=running
    → silently skipped → run stuck at 'running' forever.

    The fix: correct table name + re-fetch run/task after any rollback.
    """

    async def test_zombie_run_is_reclaimed_and_re_executed(self):
        """A run stuck in 'running' beyond the zombie threshold is reclaimed
        (set to failed) and then re-executed in the same dispatch."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        # Run started 2500 seconds ago — well beyond the 2400s zombie threshold
        old_start = datetime.now(UTC) - timedelta(seconds=2500)
        mock_run = _make_run(status=RunStatus.running, started_at=old_start)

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
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.running,)
        mock_db.execute = AsyncMock(return_value=mock_result)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "reclaimed and done", "output_data": None}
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

        # The handler must have been called (run was reclaimed and re-executed)
        mock_handler.assert_called_once()
        # Run ends as success after handler completes
        assert mock_run.status == RunStatus.success

    async def test_handler_exception_ends_run_as_failed_not_running(self):
        """Core bug fix: when the handler raises, the run must end as 'failed',
        never remain stuck at 'running'.

        This is the production scenario: handler raises → rollback → re-fetch
        run from DB → set status=failed → commit.  Without the re-fetch, the
        rollback expires 'run' and accessing run.started_at triggers
        MissingGreenlet, leaving status=running in the DB.
        """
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
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.pending,)
        mock_db.execute = AsyncMock(return_value=mock_result)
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

        # CRITICAL: run must be failed, not running
        assert mock_run.status == RunStatus.failed
        assert mock_run.error_message is not None
        assert "db constraint violated" in mock_run.error_message
        # rollback must have been called to clear asyncpg broken-transaction state
        mock_db.rollback.assert_called()
        # run must have been re-fetched after rollback (get called more than once
        # for ScheduledTaskRun)
        run_fetch_calls = [
            call
            for call in mock_db.get.call_args_list
            if call.args
            and hasattr(call.args[0], "__name__")
            and call.args[0].__name__ == "ScheduledTaskRun"
        ]
        assert len(run_fetch_calls) >= 2, (
            "run must be re-fetched after rollback to avoid MissingGreenlet on expired attrs"
        )

    async def test_failed_run_is_retried_on_re_dispatch(self):
        """A run with status=failed is treated as a retry (re-executed).
        This covers the 'Trigger Now' button on a previously-failed automation."""
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run = _make_run(status=RunStatus.failed)
        mock_run.started_at = datetime.now(UTC) - timedelta(minutes=5)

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
        mock_result = MagicMock()
        mock_result.fetchone.return_value = (RunStatus.failed,)
        mock_db.execute = AsyncMock(return_value=mock_result)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        mock_handler = AsyncMock(
            return_value={"output_text": "retry succeeded", "output_data": None}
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

        mock_handler.assert_called_once()
        assert mock_run.status == RunStatus.success

    async def test_sqlite_fallback_refetches_task_after_rollback(self):
        """After the SQLite SKIP LOCKED fallback triggers rollback(), both
        task and the run object must be re-fetched before use.

        rollback() expires ALL in-session objects regardless of expire_on_commit.
        Accessing an expired attribute (task.task_type) in an async context
        raises MissingGreenlet — the same root cause as the production bug.
        """
        from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskType

        mock_task = _make_task(task_type=ScheduledTaskType.compliance_scan)
        mock_run_obj = MagicMock()
        mock_run_obj.status = RunStatus.pending
        mock_run_obj.started_at = None
        mock_run_obj.finished_at = None
        mock_run_obj.duration_ms = None

        task_get_count = {"n": 0}
        mock_db = AsyncMock()

        def _get_side_effect(model_class, obj_id):
            from fleetmule_core.models.scheduled_task import (
                ScheduledTask,
                ScheduledTaskRun,
            )

            if model_class is ScheduledTask:
                task_get_count["n"] += 1
                return mock_task
            if model_class is ScheduledTaskRun:
                return mock_run_obj
            return None

        mock_db.get = AsyncMock(side_effect=_get_side_effect)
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

        # task must be fetched at least twice: once before the guard, once after rollback
        assert task_get_count["n"] >= 2, (
            f"ScheduledTask must be re-fetched after rollback; got {task_get_count['n']} fetch(es)"
        )
        mock_db.rollback.assert_called()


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
            ScheduledTaskType.inactive_candidate_followup,
            ScheduledTaskType.weekly_kpi_report,
            ScheduledTaskType.document_ai_backfill,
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


_SCAN = {"generated": 1, "updated": 0, "auto_resolved": 0, "total_active": 1}


def _savepoint_db() -> AsyncMock:
    """An AsyncMock session whose ``begin_nested()`` is an async context
    manager, as the compliance scan runs each sweep in a savepoint."""
    db = AsyncMock()
    savepoint = MagicMock()
    savepoint.__aenter__ = AsyncMock(return_value=None)
    savepoint.__aexit__ = AsyncMock(return_value=False)
    db.begin_nested = MagicMock(return_value=savepoint)
    return db


def _sweeps(stalled=0, expiring=0, due_soon=0, overdue_disputes=0):
    """Patch the scan's four sweeps with doubles returning these counts, so a
    test reads what the sweeps reported rather than a failure the scan
    swallowed. Returns the patches and the doubles, by sweep name."""
    doubles = {
        "emit_stalled_candidates": AsyncMock(return_value=stalled),
        "notify_expiring_documents": AsyncMock(return_value=expiring),
        "notify_tasks_due_soon": AsyncMock(return_value=due_soon),
        "follow_up_overdue_disputes": AsyncMock(return_value=overdue_disputes),
    }
    patches = [
        # ``create``: the pinned fleetmule-core may predate a sweep.
        patch(f"fleetmule_core.services.readiness_sweeps.{name}", double, create=True)
        for name, double in doubles.items()
    ]
    return patches, doubles


class TestComplianceScanHandler:
    async def test_system_task_calls_generate_client_alerts(self):
        """For is_system=True, _compliance_scan_system is called."""
        mock_task = _make_task(is_system=True)
        mock_db = _savepoint_db()

        scan_result = {
            "generated": 3,
            "updated": 1,
            "auto_resolved": 0,
            "total_active": 4,
        }
        sweep_patches, sweeps = _sweeps(
            stalled=2, expiring=5, due_soon=1, overdue_disputes=3
        )

        with (
            patch(
                "fleetmule_core.services.compliance_service.generate_client_alerts",
                new_callable=AsyncMock,
                return_value=scan_result,
            ),
            sweep_patches[0],
            sweep_patches[1],
            sweep_patches[2],
            sweep_patches[3],
        ):
            from src.workers.tasks.automation_runner import _handle_compliance_scan

            result = await _handle_compliance_scan(mock_db, mock_task, None)

        assert "output_text" in result
        assert "Generated: 3" in result["output_text"]
        # The scan's own numbers, unchanged, plus what the sweeps that ride
        # along here found. They are reported rather than folded in because
        # "no alerts and two stalled candidates" and "no alerts and none" are
        # different answers about the same run.
        assert result["output_data"] == {
            **scan_result,
            "stalled_candidates": 2,
            "expiring_documents": 5,
            "tasks_due_soon": 1,
            "overdue_disputes": 3,
        }
        for double in sweeps.values():
            double.assert_awaited_once_with(mock_db, mock_task.client_id)
        # One savepoint per sweep.
        assert mock_db.begin_nested.call_count == 4

    async def test_system_task_runs_the_task_due_soon_sweep(self):
        """task_due_soon has no producer but this sweep, so the scan must run it."""
        mock_task = _make_task(is_system=True, client_id=7)
        mock_db = _savepoint_db()
        sweep_patches, sweeps = _sweeps(due_soon=2)

        with (
            patch(
                "fleetmule_core.services.compliance_service.generate_client_alerts",
                new_callable=AsyncMock,
                return_value=_SCAN,
            ),
            sweep_patches[0],
            sweep_patches[1],
            sweep_patches[2],
            sweep_patches[3],
        ):
            from src.workers.tasks.automation_runner import _handle_compliance_scan

            result = await _handle_compliance_scan(mock_db, mock_task, None)

        sweeps["notify_tasks_due_soon"].assert_awaited_once_with(mock_db, 7)
        assert result["output_data"]["tasks_due_soon"] == 2

    async def test_a_failing_task_due_soon_sweep_does_not_fail_the_scan(self):
        mock_task = _make_task(is_system=True, client_id=7)
        mock_db = _savepoint_db()
        sweep_patches, sweeps = _sweeps(stalled=4)
        sweeps["notify_tasks_due_soon"].side_effect = RuntimeError("boom")

        with (
            patch(
                "fleetmule_core.services.compliance_service.generate_client_alerts",
                new_callable=AsyncMock,
                return_value=_SCAN,
            ),
            sweep_patches[0],
            sweep_patches[1],
            sweep_patches[2],
            sweep_patches[3],
        ):
            from src.workers.tasks.automation_runner import _handle_compliance_scan

            result = await _handle_compliance_scan(mock_db, mock_task, None)

        assert result["output_data"]["generated"] == 1
        assert result["output_data"]["tasks_due_soon"] == 0
        # The sweep before it still reports, so only the failing one was lost.
        assert result["output_data"]["stalled_candidates"] == 4
        # The scan's alerts were committed before any sweep ran; the failure
        # unwinds only its own savepoint.
        mock_db.commit.assert_awaited()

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

    # -- Prettified report: _compliance_scan_report() ----------------------

    async def test_zero_alerts_returns_all_clear_text_and_markdown(self):
        """0 active alerts -> a fixed all-clear message, no delta/link section."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result([]))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        assert result["output_text"] == "✅ All clear — no active compliance alerts."
        assert (
            result["output_data"]["telegram_markdown"]
            == "✅ All clear — no active compliance alerts."
        )
        assert result["output_data"]["active_alerts"] == 0

    async def test_severity_emojis_present_and_unknown_severity_does_not_crash(self):
        """Known severities get their emoji; an unknown severity falls back to '•'."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [
            _make_alert("cdl", "critical", "Critical alert"),
            _make_alert("cdl", "warning", "Warning alert"),
            _make_alert("cdl", "info", "Info alert"),
            _make_alert("cdl", "mystery", "Unknown severity alert"),
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        text = result["output_text"]
        assert "🔴" in text
        assert "🟡" in text
        assert "🔵" in text
        assert "•" in text
        assert result["output_data"]["by_severity"]["mystery"] == 1

    async def test_category_display_name_humanized_raw_keys_preserved(self):
        """'doc:X' -> 'X' and 'cdl' -> 'CDL' for display; raw keys stay in output_data."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [
            _make_alert("doc:Medical Card", "warning", "Medical card expiring"),
            _make_alert("cdl", "critical", "CDL expiring"),
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        text = result["output_text"]
        assert "Medical Card" in text
        assert "doc:Medical Card" not in text
        assert "CDL" in text
        assert set(result["output_data"]["by_category"].keys()) == {
            "doc:Medical Card",
            "cdl",
        }

    async def test_alert_line_uses_category_name_when_due_date_present(self):
        """With a due date the line shows the category name — alert titles embed
        status wording ('Expiring in 6 Days') that duplicates the due phrase."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        now = datetime.now(UTC)
        alerts = [
            _make_alert(
                "doc:Clean air emissions certificate",
                "critical",
                "Clean air emissions certificate Expiring in 6 Days",
                entity_name="230793",
                due_date=now + timedelta(days=6),
            ),
            _make_alert(
                "doc:Road Test Certificate",
                "warning",
                "Missing Road Test Certificate",
                entity_name="TOMAS GARCIA",
            ),
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        text = result["output_text"]
        # Dated alert: title's embedded status wording is not repeated.
        assert "Expiring in 6 Days" not in text
        assert "🔴 Clean air emissions certificate — 230793 · expires" in text
        # Undated alert: title is kept as-is.
        assert "🟡 Missing Road Test Certificate — TOMAS GARCIA" in text

    async def test_markdown_uses_list_items_and_blank_line_separation(self):
        """GFM collapses single newlines, so the markdown variant renders alerts
        and categories as '- ' list items with blank lines around headers and
        overflow notes; the plain variant keeps bare lines."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [
            _make_alert(f"doc:Category {i % 7}", "info", f"Alert {i}")
            for i in range(12)
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        md_lines = result["output_data"]["telegram_markdown"].split("\n")
        top_idx = md_lines.index("**Top alerts**")
        # Blank line between header and the list.
        assert md_lines[top_idx + 1] == ""
        # All 10 shown alerts are list items.
        alert_items = md_lines[top_idx + 2 : top_idx + 12]
        assert all(line.startswith("- ") for line in alert_items)
        # Overflow note is blank-line separated from the list.
        more_idx = md_lines.index("+2 more alerts")
        assert md_lines[more_idx - 1] == ""
        cat_idx = md_lines.index("**By category**")
        assert md_lines[cat_idx + 1] == ""
        assert md_lines[cat_idx + 2].startswith("- ")
        more_cat_idx = md_lines.index("+2 more categories")
        assert md_lines[more_cat_idx - 1] == ""

        # Plain text keeps bare lines (no markdown list syntax).
        assert not any(
            line.startswith("- ") for line in result["output_text"].split("\n")
        )

    async def test_top_alerts_sorted_by_severity_then_soonest_due_no_date_last(self):
        """Critical-with-later-date sorts before warning; ties break on soonest due."""
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        now = datetime.now(UTC)
        alerts = [
            _make_alert(
                "cdl", "warning", "Warning soon", due_date=now + timedelta(days=2)
            ),
            _make_alert(
                "cdl", "critical", "Critical later", due_date=now + timedelta(days=30)
            ),
            _make_alert("cdl", "critical", "Critical no date", due_date=None),
            _make_alert(
                "cdl",
                "critical",
                "Critical soonest",
                due_date=now + timedelta(days=1),
            ),
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        titles = [item["title"] for item in result["output_data"]["items"]]
        assert titles == [
            "Critical soonest",
            "Critical later",
            "Critical no date",
            "Warning soon",
        ]

    async def test_top_alerts_capped_at_10_with_more_alerts_suffix(self):
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "info", f"Alert {i}") for i in range(12)]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        text = result["output_text"]
        assert text.count("Alert ") == 10
        assert "+2 more alerts" in text

    async def test_categories_capped_at_5_with_more_categories_suffix(self):
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [
            _make_alert(f"doc:Category {i}", "info", f"Title {i}") for i in range(7)
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        text = result["output_text"]
        assert text.count("Category ") == 5
        assert "+2 more categories" in text

    async def test_delta_shows_increase_since_previous_successful_run(self):
        mock_task = _make_task(is_system=False, client_id=5, task_id=1)
        mock_run = _make_run(run_id=200)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "info", f"Alert {i}") for i in range(90)]
        prev_run = MagicMock()
        prev_run.output_data = {"active_alerts": 87}

        mock_db.exec = AsyncMock(
            side_effect=[_alerts_exec_result(alerts), _prev_run_exec_result(prev_run)]
        )

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, mock_run)

        assert "(+3 since last run)" in result["output_text"]
        assert result["output_data"]["previous_active_alerts"] == 87

    async def test_delta_omitted_when_no_previous_run(self):
        mock_task = _make_task(is_system=False, client_id=5, task_id=1)
        mock_run = _make_run(run_id=200)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "info", "Alert 0")]

        mock_db.exec = AsyncMock(
            side_effect=[_alerts_exec_result(alerts), _prev_run_exec_result(None)]
        )

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, mock_run)

        assert "since last run" not in result["output_text"]
        assert result["output_data"]["previous_active_alerts"] is None

    async def test_delta_omitted_when_equal_to_previous_run(self):
        mock_task = _make_task(is_system=False, client_id=5, task_id=1)
        mock_run = _make_run(run_id=200)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "info", "Alert 0")]
        prev_run = MagicMock()
        prev_run.output_data = {"active_alerts": 1}

        mock_db.exec = AsyncMock(
            side_effect=[_alerts_exec_result(alerts), _prev_run_exec_result(prev_run)]
        )

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, mock_run)

        assert "since last run" not in result["output_text"]

    async def test_deep_link_only_in_telegram_markdown_not_in_output_text(self):
        mock_task = _make_task(is_system=False, client_id=42)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "critical", "CDL expiring")]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        link_fragment = "/carriers/42/compliance/alerts"
        assert link_fragment in result["output_data"]["telegram_markdown"]
        assert link_fragment not in result["output_text"]

    async def test_output_text_has_no_markdown_bold(self):
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [_make_alert("cdl", "critical", "CDL expiring")]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        assert "**" not in result["output_text"]
        assert "**" in result["output_data"]["telegram_markdown"]

    async def test_existing_output_data_keys_preserved_with_prior_shapes(self):
        mock_task = _make_task(is_system=False, client_id=5)
        mock_db = AsyncMock()

        alerts = [
            _make_alert("cdl", "critical", "CDL expiring", entity_name="Driver 1")
        ]
        mock_db.exec = AsyncMock(return_value=_alerts_exec_result(alerts))

        from src.workers.tasks.automation_runner import _compliance_scan_report

        result = await _compliance_scan_report(mock_db, mock_task, None)

        data = result["output_data"]
        assert data["active_alerts"] == 1
        assert data["by_category"] == {"cdl": 1}
        assert data["by_severity"] == {"critical": 1}
        assert len(data["items"]) == 1
        item = data["items"][0]
        assert set(item.keys()) == {
            "category",
            "severity",
            "title",
            "entity_name",
            "due_date",
        }


# ---------------------------------------------------------------------------
# TestInactiveCandidateFollowup
# ---------------------------------------------------------------------------


def _make_early_candidate(
    driver_id: int,
    *,
    first_name: str,
    last_name: str,
    created_at: datetime,
    stage: str = "lead",
):
    candidate = MagicMock()
    candidate.id = driver_id
    candidate.first_name = first_name
    candidate.last_name = last_name
    candidate.created_at = created_at
    candidate.status = DriverStatus(stage)
    return candidate


def _followup_exec_results(
    candidates,
    *,
    activity: dict[int, datetime] | None = None,
    candidate_activity: dict[int, datetime] | None = None,
    submitted: dict[int, datetime] | None = None,
):
    """Build the four exec() results _handle_inactive_candidate_followup issues:
    candidates, Activity feed, CandidateActivity timeline, application submissions.
    """

    def _rows(mapping, id_attr, ts_attr):
        rows = []
        for entity_id, ts in (mapping or {}).items():
            row = MagicMock()
            setattr(row, id_attr, entity_id)
            setattr(row, ts_attr, ts)
            rows.append(row)
        result = MagicMock()
        result.all.return_value = rows
        return result

    candidates_result = MagicMock()
    candidates_result.all.return_value = candidates

    return [
        candidates_result,
        _rows(activity, "entity_id", "last_activity"),
        _rows(candidate_activity, "driver_id", "last_activity"),
        _rows(submitted, "driver_id", "submitted_at"),
    ]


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
        mock_candidate = _make_early_candidate(
            1,
            first_name="John",
            last_name="Doe",
            created_at=now - timedelta(hours=1),
        )

        mock_db.exec = AsyncMock(
            side_effect=_followup_exec_results(
                [mock_candidate], activity={1: now - timedelta(hours=1)}
            )
        )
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

        mock_candidate = _make_early_candidate(
            2,
            first_name="Jane",
            last_name="Smith",
            created_at=now - timedelta(hours=100),
            stage="screening",
        )

        # No activity of any kind for this candidate
        mock_db.exec = AsyncMock(side_effect=_followup_exec_results([mock_candidate]))
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        # Should be in archived list
        assert len(result["output_data"]["archived"]) == 1
        assert result["output_data"]["archived"][0]["name"] == "Jane Smith"
        # The report names the stage it was archived from, not "archived".
        assert result["output_data"]["archived"][0]["stage"] == "screening"
        assert "screening" in result["output_text"]
        # Auto-archive sets the archived status and records the archive.
        assert mock_candidate.status == DriverStatus.archived
        archive_activities = [
            c.args[0]
            for c in mock_db.add.call_args_list
            if isinstance(c.args[0], CandidateActivity)
            and c.args[0].type == "candidate_archived"
        ]
        assert len(archive_activities) == 1
        assert archive_activities[0].metadata_["reason"].startswith("Auto-archived")

    async def test_a_stored_zero_archive_threshold_runs_with_the_default(self):
        """A row written before the routes checked config: archive_after_hours
        0 archived every candidate past the inactive threshold. It now runs at
        the default, so one 30 hours quiet is flagged, not archived."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 0}
        )
        mock_db = AsyncMock()
        now = datetime.now(UTC)
        candidate = _make_early_candidate(
            3,
            first_name="Quiet",
            last_name="Lead",
            created_at=now - timedelta(hours=30),
        )
        mock_db.exec = AsyncMock(side_effect=_followup_exec_results([candidate]))
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert result["output_data"]["archived"] == []
        assert [c["driver_id"] for c in result["output_data"]["inactive"]] == [3]
        assert "Auto-archive threshold: 72h" in result["output_text"]

    async def test_a_stored_text_threshold_does_not_fail_the_run(self):
        mock_task = _make_task(client_id=10, config={"inactive_hours": "24"})
        mock_db = AsyncMock()
        empty_result = MagicMock()
        empty_result.all.return_value = []
        mock_db.exec = AsyncMock(return_value=empty_result)

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert "No early-pipeline candidates" in result["output_text"]

    async def test_recent_candidate_activity_prevents_archive(self):
        """ENG-620 regression: a lead who just completed their application has a
        fresh CandidateActivity row but no carrier-feed Activity row (advance_stage
        only writes one of those for active/inactive stages). Reading the Activity
        feed alone fell back to created_at and archived them."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = _make_early_candidate(
            3,
            first_name="Bahiredin",
            last_name="Hasen",
            created_at=now - timedelta(hours=200),
            stage="screening",
        )

        mock_db.exec = AsyncMock(
            side_effect=_followup_exec_results(
                [mock_candidate],
                candidate_activity={3: now - timedelta(hours=2)},
            )
        )
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert result["output_data"]["archived"] == []
        assert result["output_data"]["inactive"] == []
        assert mock_candidate.status != DriverStatus.archived

    async def test_newest_signal_wins_across_sources(self):
        """With several signals present, the newest one decides — a stale
        Activity row must not drag `last_seen` back past a fresh one."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = _make_early_candidate(
            7,
            first_name="Multi",
            last_name="Signal",
            created_at=now - timedelta(hours=400),
        )

        mock_db.exec = AsyncMock(
            side_effect=_followup_exec_results(
                [mock_candidate],
                activity={7: now - timedelta(hours=300)},
                candidate_activity={7: now - timedelta(hours=200)},
                submitted={7: now - timedelta(hours=30)},
            )
        )
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        # 30h since the newest signal: past the 24h inactive threshold but well
        # short of the 72h archive threshold.
        assert result["output_data"]["archived"] == []
        assert len(result["output_data"]["inactive"]) == 1
        assert result["output_data"]["inactive"][0]["hours_inactive"] == 30
        assert mock_candidate.status != DriverStatus.archived

    async def test_recent_application_submission_prevents_archive(self):
        """A submitted application is proof of life even when the carrier has
        auto-advance disabled, so no stage-change activity row exists at all."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = _make_early_candidate(
            4,
            first_name="Ada",
            last_name="Lovelace",
            created_at=now - timedelta(hours=500),
        )

        mock_db.exec = AsyncMock(
            side_effect=_followup_exec_results(
                [mock_candidate], submitted={4: now - timedelta(hours=3)}
            )
        )
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert result["output_data"]["archived"] == []
        assert mock_candidate.status != DriverStatus.archived

    async def test_naive_candidate_activity_timestamp_is_compared_as_utc(self):
        """Timestamps come back naive from SQLite; they must not be treated as
        stale (or raise) when mixed with the aware `now`."""
        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = _make_early_candidate(
            5,
            first_name="Naive",
            last_name="Stamp",
            created_at=(now - timedelta(hours=300)).replace(tzinfo=None),
        )

        mock_db.exec = AsyncMock(
            side_effect=_followup_exec_results(
                [mock_candidate],
                candidate_activity={5: (now - timedelta(hours=1)).replace(tzinfo=None)},
            )
        )
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert result["output_data"]["archived"] == []
        assert mock_candidate.status != DriverStatus.archived

    async def test_auto_archive_logs_candidate_activity(self):
        """Auto-archiving must leave a trace on the candidate's own timeline —
        the driver page reads CandidateActivity, so archiving silently is what
        made this look like an unattributed recruiter action."""
        from fleetmule_core.models.candidate import CandidateActivity

        mock_task = _make_task(
            client_id=10, config={"inactive_hours": 24, "archive_after_hours": 72}
        )
        mock_db = AsyncMock()

        now = datetime.now(UTC)

        mock_candidate = _make_early_candidate(
            6,
            first_name="Stale",
            last_name="Lead",
            created_at=now - timedelta(hours=100),
        )

        mock_db.exec = AsyncMock(side_effect=_followup_exec_results([mock_candidate]))
        added: list = []
        mock_db.add = MagicMock(side_effect=added.append)
        mock_db.commit = AsyncMock()

        from src.workers.tasks.automation_runner import (
            _handle_inactive_candidate_followup,
        )

        result = await _handle_inactive_candidate_followup(mock_db, mock_task, None)

        assert len(result["output_data"]["archived"]) == 1

        # One entry: the archive itself, carrying the automation's details.
        logged = [a for a in added if isinstance(a, CandidateActivity)]
        assert len(logged) == 1
        assert logged[0].driver_id == 6
        assert logged[0].type == "candidate_archived"
        assert logged[0].metadata_["auto"] is True
        assert logged[0].metadata_["scheduled_task_id"] == mock_task.id
        assert logged[0].metadata_["previous_status"] == "lead"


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
# TestPersistBackfillExtractionError — Bug 1 fix: error-blob persistence
# ---------------------------------------------------------------------------


class TestPersistBackfillExtractionError:
    """Unit tests for _persist_backfill_extraction_error(), the helper added
    to fix the production bug where a failed extraction (e.g. document_id=287,
    a deleted S3 object) never wrote its {"error": ...} blob, so it was
    re-attempted on every subsequent daily run, and the follow-on
    PendingRollbackError that could kill the whole carrier run.

    Full end-to-end coverage (real DB, the query actually excluding the
    document on a second run) lives in
    tests/integration/test_automation_document_ai_backfill.py.
    """

    async def test_rolls_back_before_refetching_the_document(self):
        """rollback() must happen before EntityDocument.find() — asyncpg
        rejects any further query on a broken transaction until an explicit
        ROLLBACK."""
        from fleetmule_core.models.document import EntityDocument

        mock_db = AsyncMock()
        mock_doc = MagicMock()
        mock_doc.save = AsyncMock()

        call_order: list[str] = []

        async def _rollback():
            call_order.append("rollback")

        async def _find(session, document_id):
            call_order.append("find")
            return mock_doc

        mock_db.rollback = AsyncMock(side_effect=_rollback)

        with patch.object(EntityDocument, "find", AsyncMock(side_effect=_find)):
            from src.workers.tasks.automation_runner import (
                _persist_backfill_extraction_error,
            )

            await _persist_backfill_extraction_error(
                mock_db, document_id=42, error_message="boom", client_id=10
            )

        assert call_order == ["rollback", "find"]
        mock_doc.save.assert_awaited_once_with(mock_db)

    async def test_sets_error_blob_on_the_document(self):
        """extracted_data must be set to {"error": <message>} so the next
        run's `extracted_data IS NULL` filter excludes this document."""
        from fleetmule_core.models.document import EntityDocument

        mock_db = AsyncMock()
        mock_db.rollback = AsyncMock()
        mock_doc = MagicMock()
        mock_doc.save = AsyncMock()

        with patch.object(EntityDocument, "find", AsyncMock(return_value=mock_doc)):
            from src.workers.tasks.automation_runner import (
                _persist_backfill_extraction_error,
            )

            await _persist_backfill_extraction_error(
                mock_db,
                document_id=42,
                error_message="Failed to download file from S3 (NoSuchKey)",
                client_id=10,
            )

        assert mock_doc.extracted_data == {
            "error": "Failed to download file from S3 (NoSuchKey)"
        }

    async def test_noop_when_document_no_longer_exists(self):
        """If the document vanished (e.g. deleted mid-run), do nothing —
        must not raise."""
        from fleetmule_core.models.document import EntityDocument

        mock_db = AsyncMock()
        mock_db.rollback = AsyncMock()

        with patch.object(EntityDocument, "find", AsyncMock(return_value=None)):
            from src.workers.tasks.automation_runner import (
                _persist_backfill_extraction_error,
            )

            await _persist_backfill_extraction_error(
                mock_db, document_id=42, error_message="boom", client_id=10
            )

        mock_db.rollback.assert_awaited_once()

    async def test_soft_time_limit_exceeded_propagates_without_second_rollback(self):
        """SoftTimeLimitExceeded raised while persisting the error blob must
        propagate — not be treated as a generic secondary failure."""
        from celery.exceptions import SoftTimeLimitExceeded
        from fleetmule_core.models.document import EntityDocument

        mock_db = AsyncMock()
        mock_db.rollback = AsyncMock()
        mock_doc = MagicMock()
        mock_doc.save = AsyncMock(side_effect=SoftTimeLimitExceeded())

        with patch.object(EntityDocument, "find", AsyncMock(return_value=mock_doc)):
            from src.workers.tasks.automation_runner import (
                _persist_backfill_extraction_error,
            )

            with pytest.raises(SoftTimeLimitExceeded):
                await _persist_backfill_extraction_error(
                    mock_db, document_id=42, error_message="boom", client_id=10
                )

        # Only the initial rollback (before the re-fetch) — the secondary
        # "swallow and roll back again" path must not run for a timeout.
        assert mock_db.rollback.await_count == 1

    async def test_secondary_failure_is_swallowed_and_rolled_back_again(self):
        """If persisting the error blob itself fails (e.g. a dropped
        connection), the exception must be swallowed — not propagated — and
        the session rolled back again so the caller's per-document loop can
        continue to the next document instead of aborting the whole run."""
        from fleetmule_core.models.document import EntityDocument

        mock_db = AsyncMock()
        mock_db.rollback = AsyncMock()
        mock_doc = MagicMock()
        mock_doc.save = AsyncMock(side_effect=RuntimeError("connection lost"))

        with patch.object(EntityDocument, "find", AsyncMock(return_value=mock_doc)):
            from src.workers.tasks.automation_runner import (
                _persist_backfill_extraction_error,
            )

            # Must NOT raise
            await _persist_backfill_extraction_error(
                mock_db, document_id=42, error_message="boom", client_id=10
            )

        assert mock_db.rollback.await_count == 2


# ---------------------------------------------------------------------------
# TestRepairEligible
# ---------------------------------------------------------------------------


class TestRepairEligible:
    """Unit tests for _repair_eligible(), the candidate filter used by the
    document_ai_backfill repair pass (WS3.4). Full end-to-end selection
    (real DB, expiry_date window, credit-limit stop, marker persistence)
    lives in tests/integration/test_automation_document_ai_backfill.py.
    """

    def test_non_dict_extracted_data_is_not_eligible(self):
        from src.workers.tasks.automation_runner import _repair_eligible

        assert _repair_eligible(None) is False
        assert _repair_eligible("not a dict") is False
        assert _repair_eligible([1, 2, 3]) is False

    def test_error_blob_is_not_eligible(self):
        from src.workers.tasks.automation_runner import _repair_eligible

        assert _repair_eligible({"error": "boom"}) is False

    def test_already_marked_is_not_eligible(self):
        from src.workers.tasks.automation_runner import (
            REPAIR_ATTEMPTED_MARKER,
            _repair_eligible,
        )

        data = {
            "expiration_date": "2020-01-01",
            REPAIR_ATTEMPTED_MARKER: "2026-01-01T00:00:00+00:00",
        }
        assert _repair_eligible(data) is False

    def test_test_date_only_expiry_is_not_eligible(self):
        """A Drug Test result's expiry came only from test_date (always past
        by design — D5) — must not be repaired."""
        from src.workers.tasks.automation_runner import _repair_eligible

        assert _repair_eligible({"test_date": "2020-01-01"}) is False
        assert _repair_eligible({"inspection_date": "2020-01-01"}) is False

    def test_test_date_alongside_true_expiry_field_is_eligible(self):
        """If a true expiry field is also present, the test_date exemption
        does not apply."""
        from src.workers.tasks.automation_runner import _repair_eligible

        assert (
            _repair_eligible(
                {"test_date": "2020-01-01", "expiration_date": "2020-01-01"}
            )
            is True
        )

    def test_plain_expiration_fields_are_eligible(self):
        from src.workers.tasks.automation_runner import _repair_eligible

        assert _repair_eligible({"expiration_date": "2020-01-01"}) is True
        assert _repair_eligible({"registration_expiry": "2020-01-01"}) is True
        assert _repair_eligible({"license_expiration": "2020-01-01"}) is True

    def test_extracted_data_with_no_recognized_fields_is_eligible(self):
        """Neither excluded nor an obvious true-expiry field — still eligible
        (conservative default: only the documented exclusions opt a document
        out of repair)."""
        from src.workers.tasks.automation_runner import _repair_eligible

        assert _repair_eligible({"some_other_field": "value"}) is True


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
        mock_client.deleted_at = None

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

    async def test_skips_when_client_soft_deleted(self):
        """If client is soft-deleted, returns skip result without syncing.

        client_service.find_by_id filters deleted_at, so a soft-deleted
        carrier's Client row comes back with deleted_at set — find_by_id
        translates that to None, same as "not found".
        """
        mock_task = _make_task(client_id=25)
        mock_db = AsyncMock()

        mock_client = MagicMock()
        mock_client.usdot_number = "3927167"
        mock_client.deleted_at = datetime.now(UTC)

        with patch(
            "fleetmule_core.models.carrier.Carrier.find",
            new_callable=AsyncMock,
            return_value=mock_client,
        ):
            from src.workers.tasks.automation_runner import _handle_fmcsa_auto_sync

            result = await _handle_fmcsa_auto_sync(mock_db, mock_task, None)

        assert result["output_data"]["status"] == "skipped"
        assert result["output_data"]["reason"] == "client_deleted_or_missing"

    async def test_fmcsa_sync_success_returns_summary(self):
        """On success, returns a summary with inspection/violation/crash counts."""
        mock_task = _make_task(client_id=10)
        mock_db = AsyncMock()

        mock_client = MagicMock()
        mock_client.usdot_number = "1234567"
        mock_client.deleted_at = None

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
        mock_client.deleted_at = None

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


# ---------------------------------------------------------------------------
# TestReapZombieRuns — periodic beat task that clears stuck 'running' rows
# ---------------------------------------------------------------------------


class TestReapZombieRuns:
    """Tests for reap_zombie_runs() and _reap_zombie_runs_async().

    The beat task runs raw SQL against the real Postgres table.  These tests
    mock the DB session so they work on SQLite / in CI without a live Postgres.
    """

    async def test_reap_zombie_runs_async_updates_stuck_rows(self):
        """_reap_zombie_runs_async executes an UPDATE against scheduled_task_runs
        and commits when there are matching zombie rows."""
        mock_db = AsyncMock()

        # Simulate UPDATE returning two reaped IDs
        mock_result = MagicMock()
        mock_result.fetchall.return_value = [(101,), (102,)]
        mock_db.execute = AsyncMock(return_value=mock_result)
        mock_db.commit = AsyncMock()

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _reap_zombie_runs_async

            await _reap_zombie_runs_async()

        # Must execute the UPDATE
        mock_db.execute.assert_called_once()
        sql_text = str(mock_db.execute.call_args[0][0])
        assert "scheduled_task_runs" in sql_text
        assert "running" in sql_text
        assert "failed" in sql_text

        # Must commit when rows were reaped
        mock_db.commit.assert_called_once()

    async def test_reap_zombie_runs_async_no_commit_when_no_rows(self):
        """_reap_zombie_runs_async does NOT commit when no zombie rows are found."""
        mock_db = AsyncMock()

        # Simulate UPDATE returning no rows (nothing to reap)
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_db.execute = AsyncMock(return_value=mock_result)
        mock_db.commit = AsyncMock()

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _reap_zombie_runs_async

            await _reap_zombie_runs_async()

        # Execute must still be called
        mock_db.execute.assert_called_once()
        # No commit needed when nothing was reaped
        mock_db.commit.assert_not_called()

    async def test_reap_zombie_runs_async_uses_correct_table_name(self):
        """The UPDATE SQL must reference 'scheduled_task_runs', not the old wrong name."""
        mock_db = AsyncMock()

        mock_result = MagicMock()
        mock_result.fetchall.return_value = []
        mock_db.execute = AsyncMock(return_value=mock_result)

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _reap_zombie_runs_async

            await _reap_zombie_runs_async()

        sql_text = str(mock_db.execute.call_args[0][0])
        # Must use the correct Postgres table name (plural snake_case)
        assert "scheduled_task_runs" in sql_text
        # Must NOT use the old wrong table name
        assert "scheduledtaskrun" not in sql_text.replace("scheduled_task_runs", "")

    def test_reap_zombie_runs_celery_task_has_correct_name(self):
        """reap_zombie_runs Celery task must be registered under the expected name."""
        from src.workers.tasks.automation_runner import reap_zombie_runs

        assert (
            reap_zombie_runs.name
            == "src.workers.tasks.automation_runner.reap_zombie_runs"
        )

    def test_reap_zombie_runs_has_max_retries_0(self):
        """reap_zombie_runs must not autoretry — failed reaps are retried on the next beat."""
        from src.workers.tasks.automation_runner import reap_zombie_runs

        assert getattr(reap_zombie_runs, "max_retries", None) == 0

    async def test_reap_zombie_runs_async_cutoff_uses_zombie_threshold(self):
        """The UPDATE cutoff must be at least _ZOMBIE_THRESHOLD_SECONDS ago."""
        from src.workers.tasks.automation_runner import _ZOMBIE_THRESHOLD_SECONDS

        call_params: list[dict] = []

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.fetchall.return_value = []

        async def _capture_execute(stmt, params=None):
            call_params.append(params or {})
            return mock_result

        mock_db.execute = AsyncMock(side_effect=_capture_execute)

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _reap_zombie_runs_async

            before = datetime.now(UTC)
            await _reap_zombie_runs_async()
            after = datetime.now(UTC)

        assert len(call_params) == 1
        cutoff = call_params[0]["cutoff"]
        # cutoff is now() - threshold, evaluated between `before` and `after`,
        # so it falls in [before - threshold, after - threshold].
        cutoff_aware = cutoff.replace(tzinfo=UTC) if cutoff.tzinfo is None else cutoff
        earliest_cutoff = before - timedelta(seconds=_ZOMBIE_THRESHOLD_SECONDS)
        latest_cutoff = after - timedelta(seconds=_ZOMBIE_THRESHOLD_SECONDS)
        assert earliest_cutoff <= cutoff_aware <= latest_cutoff


# ---------------------------------------------------------------------------
# TestMarkRunTimeout — SoftTimeLimitExceeded handling
# ---------------------------------------------------------------------------


class TestMarkRunTimeout:
    """Tests for _mark_run_timeout() — best-effort timeout status write after
    SoftTimeLimitExceeded interrupts run_until_complete in the sync wrapper."""

    async def test_mark_run_timeout_sets_status_to_timeout(self):
        """A running run's status is set to RunStatus.timeout after SoftTimeLimitExceeded."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_run = _make_run(
            run_id=77,
            status=RunStatus.running,
            started_at=datetime.now(UTC) - timedelta(seconds=250),
        )

        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_run)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _mark_run_timeout

            await _mark_run_timeout(run_id=77)

        assert mock_run.status == RunStatus.timeout
        assert mock_run.finished_at is not None
        assert "1800s" in mock_run.error_message
        mock_db.commit.assert_called_once()

    async def test_mark_run_timeout_skips_non_running_run(self):
        """If the run is already in a terminal state, _mark_run_timeout does nothing."""
        from fleetmule_core.models.scheduled_task import RunStatus

        mock_run = _make_run(run_id=78, status=RunStatus.success)

        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_run)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _mark_run_timeout

            await _mark_run_timeout(run_id=78)

        # Status must remain success — do not overwrite terminal states
        assert mock_run.status == RunStatus.success
        mock_db.commit.assert_not_called()

    async def test_mark_run_timeout_swallows_exceptions(self):
        """Exceptions in _mark_run_timeout are caught and logged — never re-raised.

        This is a best-effort write; if the DB is down, we don't want to shadow
        the SoftTimeLimitExceeded that the Celery worker already re-raised.
        """
        mock_db = AsyncMock()
        mock_db.get = AsyncMock(side_effect=RuntimeError("connection lost"))

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _mark_run_timeout

            # Must NOT raise
            await _mark_run_timeout(run_id=99)

    async def test_mark_run_timeout_sets_duration_ms_when_started_at_set(self):
        """duration_ms is computed when started_at is available."""
        from fleetmule_core.models.scheduled_task import RunStatus

        start = datetime.now(UTC) - timedelta(seconds=250)
        mock_run = _make_run(run_id=80, status=RunStatus.running, started_at=start)

        mock_db = AsyncMock()
        mock_db.get = AsyncMock(return_value=mock_run)
        mock_db.add = MagicMock()
        mock_db.commit = AsyncMock()

        with patch(
            "src.workers.tasks.automation_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ):
            from src.workers.tasks.automation_runner import _mark_run_timeout

            await _mark_run_timeout(run_id=80)

        assert mock_run.duration_ms is not None
        assert mock_run.duration_ms > 0


# ---------------------------------------------------------------------------
# TestExecuteAutomationSoftTimeout — SoftTimeLimitExceeded in entry point
# ---------------------------------------------------------------------------


class TestExecuteAutomationSoftTimeout:
    """Tests for the SoftTimeLimitExceeded path in execute_automation()."""

    def test_soft_time_limit_exceeded_calls_mark_run_timeout_and_reraises(self):
        """When run_async raises SoftTimeLimitExceeded, execute_automation
        calls run_async again with _mark_run_timeout(run_id) then re-raises."""
        from celery.exceptions import SoftTimeLimitExceeded

        call_count = {"n": 0}

        def _fake_run_async(coro):
            call_count["n"] += 1
            # Always close/consume the coroutine to avoid 'never awaited' warnings
            coro.close()
            if call_count["n"] == 1:
                # First call: executing the main async — simulate SoftTimeLimitExceeded
                raise SoftTimeLimitExceeded()
            # Second call: executing _mark_run_timeout — return normally

        with (
            patch(
                "src.workers.tasks.automation_runner.run_async",
                side_effect=_fake_run_async,
            ),
        ):
            from src.workers.tasks.automation_runner import execute_automation

            with pytest.raises(SoftTimeLimitExceeded):
                execute_automation(task_id=1, run_id=42)

        # run_async must have been called twice: once for the main task, once for timeout mark
        assert call_count["n"] == 2

    def test_generic_exception_from_async_propagates_without_timeout_mark(self):
        """When _execute_automation_async raises a non-timeout exception,
        _mark_run_timeout is NOT called (the async handler already wrote failed status)."""
        timeout_called: list[int] = []

        def _fake_run_async(coro):
            coro.close()
            raise RuntimeError("unexpected sync error")

        async def _fake_mark_timeout(run_id: int) -> None:  # pragma: no cover
            timeout_called.append(run_id)

        with (
            patch(
                "src.workers.tasks.automation_runner.run_async",
                side_effect=_fake_run_async,
            ),
            patch(
                "src.workers.tasks.automation_runner._mark_run_timeout",
                side_effect=_fake_mark_timeout,
            ),
        ):
            from src.workers.tasks.automation_runner import execute_automation

            # Generic errors propagate straight through
            with pytest.raises(RuntimeError, match="unexpected sync error"):
                execute_automation(task_id=1, run_id=42)

        # _mark_run_timeout must NOT be called for non-timeout errors
        assert timeout_called == []
