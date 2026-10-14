"""The scheduler and a run whose message could not be published, at the far end.

The scheduler commits a run and moves its schedule on before it publishes the
run's message, so a publish that raises leaves a run nothing will execute:
``reap_zombie_runs`` only looks at ``running`` rows. The route that triggers a
run by hand closes one the same way, and has its own test.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

_usdot = itertools.count(88_300_001)


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


def _utc(value: datetime) -> datetime:
    """SQLite hands a stored instant back without its offset."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


async def _carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="Unqueued Runs Co",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _due(
    db: AsyncSession, carrier: Client, name: str, **schedule
) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name=name,
        task_type=ScheduledTaskType.compliance_scan,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=datetime.now(UTC) - timedelta(minutes=1),
        **(
            schedule
            or {"schedule_type": ScheduleType.interval, "interval_minutes": 1440}
        ),
    )
    await task.save(db)
    return task


async def _poll_refusing(db: AsyncSession, refused: set[int]) -> list[int]:
    """Run one real poll whose broker refuses the messages for *refused*, and
    return every task id a publish was attempted for."""
    from src.workers.tasks import scheduler

    def _delay(task_id: int, _run_id: int) -> None:
        if task_id in refused:
            raise ConnectionError("broker down")

    automation = MagicMock()
    automation.delay.side_effect = _delay
    with (
        patch("src.workers.tasks.scheduler.get_async_db", return_value=_db_ctx(db)),
        patch.dict(
            "sys.modules",
            {
                "src.workers.tasks.agent_runner": MagicMock(),
                "src.workers.tasks.automation_runner": MagicMock(
                    execute_automation=automation
                ),
            },
        ),
    ):
        await scheduler._poll_due_tasks_async()

    return [call.args[0] for call in automation.delay.call_args_list]


async def _runs(db: AsyncSession, task: ScheduledTask) -> list[ScheduledTaskRun]:
    runs = (
        await db.exec(
            select(ScheduledTaskRun).where(
                ScheduledTaskRun.scheduled_task_id == task.id
            )
        )
    ).all()
    for run in runs:
        await db.refresh(run)
    return list(runs)


class TestARunThatCouldNotBeQueued:
    async def test_it_is_closed_and_the_rest_of_the_pass_still_goes_out(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        refused = await _due(db, carrier, "Refused")
        queued = await _due(db, carrier, "Queued")

        attempted = await _poll_refusing(db, {refused.id})

        assert sorted(attempted) == sorted([refused.id, queued.id])
        [closed] = await _runs(db, refused)
        assert closed.status == RunStatus.failed
        assert closed.started_at is not None
        assert (closed.finished_at, closed.duration_ms) == (closed.started_at, 0)
        [pending] = await _runs(db, queued)
        assert pending.status == RunStatus.pending

    async def test_its_schedule_is_not_wound_back(self, db: AsyncSession):
        """A publish can raise after the broker took the message, and the
        occurrence would then run twice. A one-time automation stays spent; a
        person can trigger it again."""
        carrier = await _carrier(db)
        before = datetime.now(UTC)
        recurring = await _due(db, carrier, "Recurring")
        one_time = await _due(
            db,
            carrier,
            "One time",
            schedule_type=ScheduleType.once,
            run_once_at=before - timedelta(minutes=1),
        )

        await _poll_refusing(db, {recurring.id, one_time.id})

        # The poll detaches the rows it read, so read them again.
        recurring = await db.get(ScheduledTask, recurring.id)
        one_time = await db.get(ScheduledTask, one_time.id)
        assert _utc(recurring.next_run_at) > before
        assert one_time.status == ScheduledTaskStatus.completed
        for task in (recurring, one_time):
            assert [run.status for run in await _runs(db, task)] == [RunStatus.failed]

    async def test_a_close_that_fails_does_not_stop_the_pass(self, db: AsyncSession):
        carrier = await _carrier(db)
        refused = await _due(db, carrier, "Refused")
        queued = await _due(db, carrier, "Queued")

        with patch(
            "src.workers.tasks.scheduler.close_unqueued_run",
            new_callable=AsyncMock,
            side_effect=RuntimeError("database down"),
        ):
            attempted = await _poll_refusing(db, {refused.id})

        assert sorted(attempted) == sorted([refused.id, queued.id])
