"""The scheduler and a compliance reminder, at the far end.

Everything else about these rows is tested where it is decided — the preset
arithmetic in ``fleetmule-core``, the message in the sweep, the switch on the
endpoint. This is the one place the pieces have to meet: a due reminder must
be *dispatched*, and the same poll must leave it due again next period rather
than retiring it.

The retiring half is the one worth a test of its own. These rows carry
``schedule_type=interval`` with no ``interval_minutes``, which the generic
schedule arithmetic reads as "the schedule is spent" — and the poller marks a
spent task ``completed``. A reminder that sent once and then went quiet
forever would look, from every screen, exactly like one that had nothing to
say.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

# The pin window: this repo lands before the fleetmule-core release carrying
# the compliance-reminder catalog. A module-scope import of it is not a skipped
# feature — pytest aborts the *entire run* on a collection error, so nobody
# could run any of the suite until the pin moves.
pytest.importorskip(
    "fleetmule_core.constants.compliance_reminders",
    reason="fleetmule-core pin predates the compliance-reminder catalog",
)

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

_usdot = itertools.count(88_200_001)


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


async def _carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="Reminder Scheduler Co",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _reminder(
    db: AsyncSession,
    carrier: Client,
    *,
    preset_id: str = "ifta_quarterly",
    due: bool = True,
    status: ScheduledTaskStatus = ScheduledTaskStatus.active,
) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name="IFTA quarterly return",
        task_type=ScheduledTaskType.compliance_reminder,
        # The enum's default, and meaningless on this row — which is exactly
        # the condition that makes the generic arithmetic answer "spent".
        schedule_type=ScheduleType.interval,
        status=status,
        delivery_channels=[],
        next_run_at=datetime.now(UTC) - timedelta(minutes=1) if due else None,
        is_system=True,
        config={"preset_id": preset_id, "lead_days": None},
    )
    await task.save(db)
    return task


async def _poll(db: AsyncSession) -> set[int]:
    """Run one real poll, returning the task ids handed to a runner."""
    from src.workers.tasks import scheduler

    automation = MagicMock()
    cron = MagicMock()
    with (
        patch("src.workers.tasks.scheduler.get_async_db", return_value=_db_ctx(db)),
        patch.dict(
            "sys.modules",
            {
                "src.workers.tasks.agent_runner": MagicMock(execute_cron_agent=cron),
                "src.workers.tasks.automation_runner": MagicMock(
                    execute_automation=automation
                ),
            },
        ),
    ):
        await scheduler._poll_due_tasks_async()

    return {
        call.args[0]
        for call in list(automation.delay.call_args_list)
        + list(cron.delay.call_args_list)
    }


class TestTheSchedulerRunsComplianceReminders:
    async def test_a_due_reminder_is_dispatched(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _reminder(db, carrier)

        assert task.id in await _poll(db)

        runs = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.scheduled_task_id == task.id
                )
            )
        ).all()
        assert len(runs) == 1

    async def test_the_same_poll_leaves_it_due_again_not_completed(
        self, db: AsyncSession
    ):
        """The silent, terminal failure this whole seam exists to avoid."""
        carrier = await _carrier(db)
        task = await _reminder(db, carrier)
        before = datetime.now(UTC)

        await _poll(db)

        # The poll detaches the rows it read, so read the row again.
        task = await db.get(ScheduledTask, task.id)
        assert task.status == ScheduledTaskStatus.active, (
            "the reminder was retired after one send"
        )
        assert task.next_run_at is not None
        # Strictly later, or it is due again on the very next poll and runs
        # once a minute for the whole lead window, writing a run row each time.
        assert task.next_run_at.replace(tzinfo=UTC) > before

    async def test_polling_twice_produces_one_run(self, db: AsyncSession):
        """The rescheduling above, stated as what a carrier would see."""
        carrier = await _carrier(db)
        task = await _reminder(db, carrier)

        await _poll(db)
        second = await _poll(db)

        assert task.id not in second
        runs = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.scheduled_task_id == task.id
                )
            )
        ).all()
        assert len(runs) == 1

    async def test_a_paused_reminder_is_never_due(self, db: AsyncSession):
        """Seeded rows are paused with a NULL ``next_run_at``; the poller drops
        a NULL rather than matching it."""
        carrier = await _carrier(db)
        paused = await _reminder(
            db, carrier, due=False, status=ScheduledTaskStatus.paused
        )
        # A due row alongside it, so a poll that dispatches nothing at all
        # cannot pass this by accident.
        other = ScheduledTask(
            client_id=carrier.id,
            name="Compliance Scan",
            task_type=ScheduledTaskType.compliance_scan,
            interval_minutes=360,
            status=ScheduledTaskStatus.active,
            delivery_channels=[],
            next_run_at=datetime.now(UTC) - timedelta(minutes=1),
            is_system=True,
        )
        await other.save(db)

        dispatched = await _poll(db)

        assert other.id in dispatched
        assert paused.id not in dispatched
