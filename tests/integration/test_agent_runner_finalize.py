"""
Integration tests for cron-agent run finalization
(``_record_usage_and_deliver`` in ``src/workers/tasks/agent_runner.py``).

Uses a real (in-memory SQLite) database and verifies durability from a
completely fresh session: the usage row and the delivery ledger must
survive the worker session's close, which rolls back anything that was
only flushed.
"""

from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from fleetmule_core.models.usage_record import UsageRecord
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks.agent_runner import _record_usage_and_deliver

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_engine():
    """A dedicated, disposable in-memory engine per test."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture
async def sqlmodel_db(sqlmodel_engine):
    async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as session:
        yield session


async def _make_fixtures(db: AsyncSession) -> tuple[ScheduledTask, ScheduledTaskRun]:
    carrier = Client(
        name="Cron Finalize Carrier LLC",
        usdot_number="7771001",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    task = ScheduledTask(
        client_id=carrier.id,
        name="Nightly Fleet Digest",
        task_type=ScheduledTaskType.cron_agent,
        interval_minutes=1440,
        delivery_channels=["telegram"],
        telegram_chat_ids=["-100200300"],
        agent_prompt="Summarize fleet status.",
    )
    await task.save(db)
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=carrier.id,
        status=RunStatus.success,
        output_text="All 5 vehicles are road-ready.",
        input_tokens=100,
        output_tokens=50,
    )
    await run.save(db)
    return task, run


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_and_delivery_survive_session_close(sqlmodel_engine, sqlmodel_db):
    """The worker session is closed (implicit rollback) right after
    finalization — the usage row and the delivery ledger must have been
    committed by then, not merely flushed."""
    task, run = await _make_fixtures(sqlmodel_db)

    with patch(
        "fleetmule_core.services.tasks_service._deliver_telegram",
        new_callable=AsyncMock,
        return_value=True,
    ):
        await _record_usage_and_deliver(
            sqlmodel_db, task, run, turn_note={}, turn_trace=None
        )
    await sqlmodel_db.close()

    async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as check:
        usage = (
            await check.exec(
                select(UsageRecord).where(UsageRecord.carrier_id == task.client_id)
            )
        ).first()
        assert usage is not None
        assert usage.source == "cron_agent"

        fresh_run = await check.get(ScheduledTaskRun, run.id)
        assert fresh_run.delivered_channels == ["telegram"]


@pytest.mark.asyncio
async def test_failed_usage_write_does_not_block_delivery(sqlmodel_engine, sqlmodel_db):
    """A usage-write failure rolls the session back (expiring every loaded
    object) — delivery must still run on re-fetched objects and persist."""
    task, run = await _make_fixtures(sqlmodel_db)

    with (
        patch(
            "fleetmule_core.services.usage.usage_service.record_usage",
            new_callable=AsyncMock,
            side_effect=RuntimeError("usage backend down"),
        ),
        patch(
            "fleetmule_core.services.tasks_service._deliver_telegram",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_telegram,
    ):
        await _record_usage_and_deliver(
            sqlmodel_db, task, run, turn_note={}, turn_trace=None
        )
    await sqlmodel_db.close()

    mock_telegram.assert_awaited_once()
    async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as check:
        fresh_run = await check.get(ScheduledTaskRun, run.id)
        assert fresh_run.delivered_channels == ["telegram"]
