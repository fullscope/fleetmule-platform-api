"""The scheduler's poll on a session that owns its own transaction.

The shared ``db`` fixture binds the session to an already-begun connection, so a
``rollback()`` there unwinds the whole test. These tests need the production
shape instead — ``get_async_db()`` hands the poller a session bound to the
engine, where ``commit()`` is durable, ``rollback()`` undoes only what came
after it, and a rollback expires every instance the session holds.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import scheduler

_usdot = itertools.count(88_400_001)


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    yield engine
    await engine.dispose()


def _session(engine) -> AsyncSession:
    # The worker's own session settings — see ``get_async_db``.
    return AsyncSession(engine, expire_on_commit=False)


async def _due_tasks(engine, count: int) -> list[int]:
    async with _session(engine) as db:
        carrier = Client(
            name="Real Session Co",
            usdot_number=str(next(_usdot)),
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        ids = []
        for n in range(count):
            task = ScheduledTask(
                client_id=carrier.id,
                name=f"Due {n}",
                task_type=ScheduledTaskType.compliance_scan,
                status=ScheduledTaskStatus.active,
                schedule_type=ScheduleType.interval,
                interval_minutes=1440,
                delivery_channels=[],
                next_run_at=datetime.now(UTC) - timedelta(minutes=1),
            )
            await task.save(db)
            ids.append(task.id)
        return ids


async def _poll(engine, automation: MagicMock) -> None:
    @asynccontextmanager
    async def _db():
        async with _session(engine) as db:
            yield db

    with (
        patch("src.workers.tasks.scheduler.get_async_db", _db),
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


async def _run_task_ids(engine) -> list[int]:
    async with _session(engine) as db:
        rows = (await db.exec(select(ScheduledTaskRun.scheduled_task_id))).all()
    return sorted(rows)


class TestOneTaskFailingDoesNotStopThePass:
    async def test_the_next_task_is_still_dispatched(self, engine):
        """A task whose next run cannot be computed is rolled back and logged,
        and the tasks after it still go out. The rollback expires every
        instance in the session; reading one afterwards raised
        ``MissingGreenlet`` from the ``except`` and out of the loop."""
        failing, healthy = await _due_tasks(engine, 2)
        real = scheduler._calculate_next_run

        def _next_run(task):
            if task.id == failing:
                raise KeyError("preset not in catalog")
            return real(task)

        automation = MagicMock()
        with patch.object(scheduler, "_calculate_next_run", _next_run):
            await _poll(engine, automation)

        assert [c.args[0] for c in automation.delay.call_args_list] == [healthy]
        assert await _run_task_ids(engine) == [healthy]

    async def test_a_failure_after_the_first_task_spares_the_rest(self, engine):
        """The same failure part-way through: everything before it and after it
        is dispatched."""
        first, failing, last = await _due_tasks(engine, 3)
        real = scheduler._calculate_next_run

        def _next_run(task):
            if task.id == failing:
                raise KeyError("preset not in catalog")
            return real(task)

        automation = MagicMock()
        with patch.object(scheduler, "_calculate_next_run", _next_run):
            await _poll(engine, automation)

        assert sorted(c.args[0] for c in automation.delay.call_args_list) == [
            first,
            last,
        ]
        assert await _run_task_ids(engine) == [first, last]
