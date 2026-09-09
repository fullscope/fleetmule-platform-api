"""Integration test: the scheduler must not dispatch due tasks for a
soft-deleted carrier (ENG-497).

Uses the real (in-memory) test DB via the shared ``db`` fixture, rather than
the pure-mock style of ``test_scheduler_unit.py`` — the fix under test is a
SQL join/filter that a fully mocked ``select()`` can't meaningfully exercise.

asyncio_mode = "auto" — bare ``async def test_*`` functions work without a
decorator (see test_scheduler_unit.py's module docstring for confirmation of
this repo's pytest config).
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from sqlmodel.ext.asyncio.session import AsyncSession


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


_usdot = itertools.count(88_200_001)


async def _make_carrier(
    db: AsyncSession, *, name: str, deleted: bool = False
) -> Client:
    # ``usdot_number`` is NOT NULL and unique. Omitting it made both tests in
    # this file fail at the insert, so neither had exercised the scheduler for
    # some time.
    carrier = Client(
        name=name,
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    if deleted:
        carrier.deleted_at = datetime.now(UTC)
    await carrier.save(db)
    return carrier


async def _make_due_task(db: AsyncSession, *, carrier_id: int) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier_id,
        name="Compliance Scan",
        task_type=ScheduledTaskType.compliance_scan,
        interval_minutes=360,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=datetime.now(UTC) - timedelta(minutes=1),
        is_system=True,
    )
    await task.save(db)
    return task


class TestSchedulerExcludesSoftDeletedCarriers:
    async def test_soft_deleted_carrier_task_not_dispatched(self, db: AsyncSession):
        from src.workers.tasks import scheduler

        active_carrier = await _make_carrier(db, name="Active Carrier")
        deleted_carrier = await _make_carrier(db, name="Deleted Carrier", deleted=True)

        active_task = await _make_due_task(db, carrier_id=active_carrier.id)
        deleted_task = await _make_due_task(db, carrier_id=deleted_carrier.id)

        mock_automation_task = MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=MagicMock()
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
        ):
            await scheduler._poll_due_tasks_async()

        dispatched_task_ids = {
            call.args[0] for call in mock_automation_task.delay.call_args_list
        }
        assert active_task.id in dispatched_task_ids
        assert deleted_task.id not in dispatched_task_ids
