"""P4R-08: stale ``pending`` scheduled_task_runs are closed.

``reap_zombie_runs`` only looks at ``running``. The sweeper and the one-time
script close ``pending`` rows nothing will execute, through one shared service.

asyncio_mode = "auto" - bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.stale_pending_runs import (
    STALE_PENDING_ERROR_MESSAGE,
    close_stale_pending_runs,
    find_stale_pending_run_ids,
)

_usdot = itertools.count(88_400_001)
_SIX_HOURS = timedelta(hours=6)


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


async def _task(db: AsyncSession) -> ScheduledTask:
    carrier = Client(
        name="Stale Pending Co",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    task = ScheduledTask(
        client_id=carrier.id,
        name="scan",
        task_type=ScheduledTaskType.compliance_scan,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        schedule_type=ScheduleType.interval,
        interval_minutes=1440,
        next_run_at=datetime.now(UTC) + timedelta(days=1),
    )
    await task.save(db)
    return task


async def _run(
    db: AsyncSession,
    task: ScheduledTask,
    *,
    age: timedelta,
    status: RunStatus = RunStatus.pending,
    started_at: datetime | None = None,
) -> ScheduledTaskRun:
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=task.client_id,
        status=status,
        started_at=started_at,
    )
    await run.save(db)
    run.created_at = datetime.now(UTC) - age
    await run.save(db)
    return run


class TestCloseStalePendingRuns:
    async def test_pending_run_seven_hours_old_is_failed_with_the_message(
        self, db: AsyncSession
    ):
        task = await _task(db)
        run = await _run(db, task, age=timedelta(hours=7))

        closed = await close_stale_pending_runs(db, older_than=_SIX_HOURS)

        assert closed == [run.id]
        await db.refresh(run)
        assert run.status == RunStatus.failed
        assert run.error_message == STALE_PENDING_ERROR_MESSAGE
        assert run.finished_at is not None
        assert abs(_utc(run.finished_at) - datetime.now(UTC)) < timedelta(minutes=1)

    async def test_pending_run_thirty_minutes_old_is_untouched(self, db: AsyncSession):
        task = await _task(db)
        run = await _run(db, task, age=timedelta(minutes=30))

        closed = await close_stale_pending_runs(db, older_than=_SIX_HOURS)

        assert closed == []
        await db.refresh(run)
        assert run.status == RunStatus.pending
        assert run.error_message is None
        assert run.finished_at is None

    async def test_run_inside_the_longest_countdown_is_untouched(
        self, db: AsyncSession
    ):
        """A 90 minute old pending run may still hold a 1 h coalesce countdown."""
        task = await _task(db)
        run = await _run(db, task, age=timedelta(minutes=90))

        assert await close_stale_pending_runs(db, older_than=_SIX_HOURS) == []
        await db.refresh(run)
        assert run.status == RunStatus.pending

    async def test_only_pending_rows_are_touched(self, db: AsyncSession):
        task = await _task(db)
        old = timedelta(hours=10)
        running = await _run(db, task, age=old, status=RunStatus.running)
        success = await _run(db, task, age=old, status=RunStatus.success)
        stale = await _run(db, task, age=old)

        closed = await close_stale_pending_runs(db, older_than=_SIX_HOURS)

        assert closed == [stale.id]
        for run, expected in ((running, RunStatus.running), (success, "success")):
            await db.refresh(run)
            assert run.status == expected
            assert run.error_message is None

    async def test_second_pass_finds_nothing(self, db: AsyncSession):
        task = await _task(db)
        await _run(db, task, age=timedelta(hours=7))

        assert len(await close_stale_pending_runs(db, older_than=_SIX_HOURS)) == 1
        assert await close_stale_pending_runs(db, older_than=_SIX_HOURS) == []

    async def test_client_filter_limits_the_close(self, db: AsyncSession):
        mine = await _task(db)
        other = await _task(db)
        mine_run = await _run(db, mine, age=timedelta(hours=7))
        other_run = await _run(db, other, age=timedelta(hours=7))

        closed = await close_stale_pending_runs(
            db, older_than=_SIX_HOURS, client_id=mine.client_id
        )

        assert closed == [mine_run.id]
        await db.refresh(other_run)
        assert other_run.status == RunStatus.pending

    async def test_find_is_read_only(self, db: AsyncSession):
        task = await _task(db)
        run = await _run(db, task, age=timedelta(hours=7))

        assert await find_stale_pending_run_ids(db, older_than=_SIX_HOURS) == [run.id]
        await db.refresh(run)
        assert run.status == RunStatus.pending

    async def test_log_truncates_the_id_list_to_one_hundred(self, db: AsyncSession):
        task = await _task(db)
        for _ in range(105):
            db.add(
                ScheduledTaskRun(
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    status=RunStatus.pending,
                    created_at=datetime.now(UTC) - timedelta(hours=8),
                )
            )
        await db.flush()

        with patch("src.services.stale_pending_runs.logger") as log:
            closed = await close_stale_pending_runs(db, older_than=_SIX_HOURS)

        assert len(closed) == 105
        kwargs = log.warning.call_args.kwargs
        assert log.warning.call_args.args[0] == (
            "automation_runner_stale_pending_runs_closed"
        )
        assert kwargs["count"] == 105
        assert len(kwargs["run_ids"]) == 100


class TestSweeperTask:
    async def test_sweeper_closes_stale_and_commits(self, db: AsyncSession):
        from src.workers.tasks import automation_runner

        task = await _task(db)
        stale = await _run(db, task, age=timedelta(hours=7))
        fresh = await _run(db, task, age=timedelta(minutes=30))

        with patch.object(automation_runner, "get_async_db") as get_db:
            get_db.return_value = _db_ctx(db)
            closed = await automation_runner._sweep_stale_pending_runs_async()

        assert closed == [stale.id]
        await db.refresh(stale)
        await db.refresh(fresh)
        assert stale.status == RunStatus.failed
        assert fresh.status == RunStatus.pending

    async def test_sweeper_does_not_commit_when_nothing_is_stale(
        self, db: AsyncSession
    ):
        from src.workers.tasks import automation_runner

        task = await _task(db)
        await _run(db, task, age=timedelta(minutes=5))

        with (
            patch.object(automation_runner, "get_async_db") as get_db,
            patch.object(db, "commit") as commit,
        ):
            get_db.return_value = _db_ctx(db)
            assert await automation_runner._sweep_stale_pending_runs_async() == []

        commit.assert_not_called()

    async def test_zombie_reaper_still_only_touches_running(self):
        """The existing reaper's SQL is unchanged by the sweeper."""
        import inspect

        from src.workers.tasks import automation_runner

        source = inspect.getsource(automation_runner._reap_zombie_runs_async)
        assert "status = 'running'" in source
        assert "pending" not in source

    def test_sweeper_is_scheduled_every_five_minutes_on_the_default_queue(self):
        from src.workers.celery_app import app

        entry = app.conf.beat_schedule["sweep-stale-pending-automation-runs"]
        name = "src.workers.tasks.automation_runner.sweep_stale_pending_runs"
        assert entry["task"] == name
        assert entry["schedule"] == 300.0
        assert app.amqp.router.route({}, name)["queue"].name == "celery"


class TestCleanupScript:
    async def test_dry_run_changes_nothing(self, db: AsyncSession):
        from scripts.close_stale_pending_runs import run

        task = await _task(db)
        stale = await _run(db, task, age=timedelta(hours=7))

        ids = await run(db, older_than_hours=6, client_id=None, execute=False)

        assert ids == [stale.id]
        await db.refresh(stale)
        assert stale.status == RunStatus.pending

    async def test_execute_closes_stale_rows_only(self, db: AsyncSession):
        from scripts.close_stale_pending_runs import run

        task = await _task(db)
        stale = await _run(db, task, age=timedelta(hours=7))
        fresh = await _run(db, task, age=timedelta(minutes=30))

        ids = await run(db, older_than_hours=6, client_id=None, execute=True)

        assert ids == [stale.id]
        await db.refresh(stale)
        await db.refresh(fresh)
        assert stale.status == RunStatus.failed
        assert fresh.status == RunStatus.pending

    def test_threshold_below_the_countdown_is_rejected(self):
        import pytest

        from scripts.close_stale_pending_runs import _parse_args

        with pytest.raises(SystemExit):
            _parse_args(["--older-than-hours", "0.5"])
        assert _parse_args([]).execute is False
