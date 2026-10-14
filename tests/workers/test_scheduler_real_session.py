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
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import scheduler

_usdot = itertools.count(88_400_001)


@pytest_asyncio.fixture
async def engine(tmp_path):
    # A file, and a connection per session, so two overlapping passes are two
    # sessions on two connections, as two workers' would be.
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'scheduler.db'}",
        poolclass=NullPool,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _fast(dbapi_connection, _record):
        # Durability is not under test, and an fsync per table makes setup slow.
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA synchronous=OFF")
        cursor.execute("PRAGMA journal_mode=MEMORY")
        cursor.close()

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


class TestOverlappingPassesClaimEachTaskOnce:
    async def test_two_passes_over_the_same_due_task_make_one_run(self, engine):
        """A pass that outlives the lock's TTL overlaps the next one, and both
        read the same due row. Only the pass whose claim moves ``next_run_at``
        on from the value it read may dispatch it."""
        [task_id] = await _due_tasks(engine, 1)
        automation = MagicMock()
        real_hold_check = scheduler._carriers_holding_molly
        overlapped = False

        async def _hold_check(db, carrier_ids):
            # Called after the first pass has read its due rows and before it
            # writes: the second pass runs start to finish in that gap.
            nonlocal overlapped
            if not overlapped:
                overlapped = True
                await _poll(engine, automation)
            return await real_hold_check(db, carrier_ids)

        with patch.object(scheduler, "_carriers_holding_molly", _hold_check):
            await _poll(engine, automation)

        assert overlapped
        assert [c.args[0] for c in automation.delay.call_args_list] == [task_id]
        assert await _run_task_ids(engine) == [task_id]

    async def test_a_task_paused_after_the_read_is_not_dispatched(self, engine):
        """The claim asks the row's current status too, so a pause that lands
        between the pass's read and its write holds."""
        [task_id] = await _due_tasks(engine, 1)
        automation = MagicMock()
        real_hold_check = scheduler._carriers_holding_molly

        async def _hold_check(db, carrier_ids):
            async with _session(engine) as other:
                task = await other.get(ScheduledTask, task_id)
                task.status = ScheduledTaskStatus.paused
                await other.commit()
            return await real_hold_check(db, carrier_ids)

        with patch.object(scheduler, "_carriers_holding_molly", _hold_check):
            await _poll(engine, automation)

        automation.delay.assert_not_called()
        assert await _run_task_ids(engine) == []


class TestASpentScheduleIsRetired:
    async def test_a_one_time_task_is_completed_once_dispatched(self, engine):
        async with _session(engine) as db:
            carrier = Client(
                name="One Time Co",
                usdot_number=str(next(_usdot)),
                driver_count=0,
                vehicle_count=0,
            )
            await carrier.save(db)
            task = ScheduledTask(
                client_id=carrier.id,
                name="Once",
                task_type=ScheduledTaskType.compliance_scan,
                status=ScheduledTaskStatus.active,
                schedule_type=ScheduleType.once,
                run_once_at=datetime.now(UTC) - timedelta(minutes=1),
                delivery_channels=[],
                next_run_at=datetime.now(UTC) - timedelta(minutes=1),
            )
            await task.save(db)
            task_id = task.id

        automation = MagicMock()
        await _poll(engine, automation)

        # The run still happens — retirement is about what comes *after* it.
        assert [c.args[0] for c in automation.delay.call_args_list] == [task_id]
        async with _session(engine) as db:
            task = await db.get(ScheduledTask, task_id)
        assert task.next_run_at is None
        assert task.status == ScheduledTaskStatus.completed

    async def test_a_recurring_task_stays_active_and_moves_on(self, engine):
        [task_id] = await _due_tasks(engine, 1)
        before = datetime.now(UTC)

        await _poll(engine, MagicMock())

        async with _session(engine) as db:
            task = await db.get(ScheduledTask, task_id)
        assert task.status == ScheduledTaskStatus.active
        assert task.next_run_at.replace(tzinfo=UTC) > before


class TestACatchUpKeepsEachTaskOnItsOwnPhase:
    async def test_overdue_interval_tasks_are_not_moved_onto_one_minute(self, engine):
        """Two six-hourly tasks overdue by different amounts — as after a
        worker outage — are caught up in one pass. Each moves on from its own
        missed occurrence, so they stay apart instead of both landing six hours
        after the pass."""
        first, second = await _due_tasks(engine, 2)
        now = datetime.now(UTC)
        first_due = now - timedelta(hours=7, minutes=10)
        second_due = now - timedelta(hours=2, minutes=25)
        async with _session(engine) as db:
            for task_id, due in ((first, first_due), (second, second_due)):
                task = await db.get(ScheduledTask, task_id)
                task.interval_minutes = 360
                task.next_run_at = due
                db.add(task)
            await db.commit()

        await _poll(engine, MagicMock())

        async with _session(engine) as db:
            moved = {
                task_id: (await db.get(ScheduledTask, task_id)).next_run_at
                for task_id in (first, second)
            }
        assert moved[first].replace(tzinfo=UTC) == first_due + timedelta(hours=12)
        assert moved[second].replace(tzinfo=UTC) == second_due + timedelta(hours=6)
