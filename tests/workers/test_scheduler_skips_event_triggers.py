"""The scheduler must never pick up an event trigger.

An ``event_agent`` row is woken by a domain event, not a clock. It carries
``schedule_type=interval`` because that is the enum's default and no interval
at all, so the one thing keeping it away from ``poll_due_tasks`` is
``next_run_at`` staying NULL — the poller matches ``next_run_at <= now``, and
SQL does not match a NULL.

That is a contract between two repos: ``fleetmule-core`` seeds the row with a
NULL and asserts it there, and this is the other half — that the poller in
*this* repo really does skip it. Without the check, an event trigger reaching
the scheduler is dispatched to the automation runner, whose handler registry
has no entry for the type, and the carrier collects a failed run every poll.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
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

from tests.conftest import requires_event_agents

_usdot = itertools.count(88_100_001)


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


async def _carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="Scheduler Co",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _poll(db: AsyncSession):
    """Run one real poll, capturing what each runner was handed."""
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


@requires_event_agents
class TestTheSchedulerSkipsEventTriggers:
    async def test_an_active_event_trigger_is_never_due(self, db: AsyncSession):
        carrier = await _carrier(db)
        trigger = ScheduledTask(
            client_id=carrier.id,
            name="Tell somebody a candidate is blocked",
            task_type=ScheduledTaskType.event_agent,
            status=ScheduledTaskStatus.active,
            delivery_channels=[],
            next_run_at=None,
            is_system=True,
            config={"event_types": ["hiring_step_blocked"], "handler": "h"},
        )
        await trigger.save(db)

        # A due scheduled task alongside it, so a poll that dispatches nothing
        # at all cannot pass this by accident.
        due = ScheduledTask(
            client_id=carrier.id,
            name="Compliance Scan",
            task_type=ScheduledTaskType.compliance_scan,
            interval_minutes=360,
            status=ScheduledTaskStatus.active,
            delivery_channels=[],
            next_run_at=datetime.now(UTC) - timedelta(minutes=1),
            is_system=True,
        )
        await due.save(db)

        dispatched = await _poll(db)

        assert due.id in dispatched, "the poll dispatched nothing — proves nothing"
        assert trigger.id not in dispatched

    async def test_a_trigger_that_somehow_has_a_due_time_would_be_picked_up(
        self, db: AsyncSession
    ):
        """Why the NULL is load-bearing, stated as a test rather than a comment.

        Nothing in the schema stops an ``event_agent`` row carrying a
        ``next_run_at``; the write paths are what keep it NULL. This pins the
        consequence of getting that wrong, so the guards in
        ``update_scheduled_task`` and the catalog seeder have a reason on
        record rather than an assertion nobody can check.
        """
        carrier = await _carrier(db)
        trigger = ScheduledTask(
            client_id=carrier.id,
            name="Misconfigured trigger",
            task_type=ScheduledTaskType.event_agent,
            status=ScheduledTaskStatus.active,
            delivery_channels=[],
            next_run_at=datetime.now(UTC) - timedelta(minutes=1),
            is_system=True,
            config={"event_types": ["hiring_step_blocked"], "handler": "h"},
        )
        await trigger.save(db)

        assert trigger.id in await _poll(db)
