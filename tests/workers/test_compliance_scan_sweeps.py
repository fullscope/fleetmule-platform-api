"""The system compliance scan and the time-based sweeps that ride along with it.

On a session that owns its own transaction, as the worker's does: a sweep that
fails rolls back, and what that rollback reaches is the point of these tests.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Alert
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession
from structlog.testing import capture_logs

from src.workers.tasks.automation_runner import _execute_automation_async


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
    return AsyncSession(engine, expire_on_commit=False)


async def _scan_task(engine) -> tuple[int, int, int]:
    async with _session(engine) as db:
        carrier = Client(
            name="Sweep Co", usdot_number="9993001", driver_count=0, vehicle_count=0
        )
        await carrier.save(db)
        task = ScheduledTask(
            client_id=carrier.id,
            name="Compliance Scan",
            task_type=ScheduledTaskType.compliance_scan,
            interval_minutes=360,
            delivery_channels=[],
            is_system=True,
        )
        await task.save(db)
        run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
        await run.save(db)
        return carrier.id, task.id, run.id


async def _alerting_scan(client_id: int, db) -> dict:
    """What the real scan does to the session: write alerts, flush, no commit."""
    db.add(
        Alert(
            client_id=client_id,
            severity="warning",
            category="cdl",
            title="CDL expiring",
            message="CDL expires soon",
            entity_type="driver",
            entity_id=1,
        )
    )
    await db.flush()
    return {"generated": 1, "updated": 0, "auto_resolved": 0, "total_active": 1}


async def _run(engine, task_id: int, run_id: int, *, stalled, expiring) -> list:
    @asynccontextmanager
    async def _db():
        async with _session(engine) as db:
            yield db

    with (
        patch("src.workers.tasks.automation_runner.get_async_db", _db),
        patch(
            "fleetmule_core.services.compliance_service.generate_client_alerts",
            _alerting_scan,
        ),
        patch(
            "fleetmule_core.services.readiness_sweeps.emit_stalled_candidates",
            stalled,
        ),
        patch(
            "fleetmule_core.services.readiness_sweeps.notify_expiring_documents",
            expiring,
        ),
        capture_logs() as logs,
    ):
        await _execute_automation_async(task_id, run_id)
    return logs


class TestASweepThatFails:
    async def test_the_scan_s_alerts_persist_and_the_run_succeeds(self, engine):
        client_id, task_id, run_id = await _scan_task(engine)
        expiring = AsyncMock(return_value=2)

        logs = await _run(
            engine,
            task_id,
            run_id,
            stalled=AsyncMock(side_effect=RuntimeError("sweep broke")),
            expiring=expiring,
        )

        async with _session(engine) as db:
            alerts = (
                await db.exec(select(Alert).where(Alert.client_id == client_id))
            ).all()
            run = await db.get(ScheduledTaskRun, run_id)
        assert [a.title for a in alerts] == ["CDL expiring"]
        assert run.status == RunStatus.success, run.error_message
        assert run.output_data["stalled_candidates"] == 0
        # One sweep failing does not stop the next one.
        expiring.assert_awaited_once()
        assert run.output_data["expiring_documents"] == 2
        failures = [e for e in logs if e["event"] == "compliance_scan_sweeps_failed"]
        assert [(e["client_id"], e["sweep"]) for e in failures] == [
            (client_id, "stalled_candidates")
        ]

    async def test_a_sweep_s_own_writes_are_undone_and_the_other_s_kept(self, engine):
        """Each sweep is its own savepoint: the failing one's partial writes
        go, the one beside it keeps its own."""
        client_id, task_id, run_id = await _scan_task(engine)

        async def _half_written(db, cid):
            db.add(
                Alert(
                    client_id=cid,
                    severity="info",
                    category="stalled",
                    title="partial",
                    message="partial",
                    entity_type="driver",
                    entity_id=2,
                )
            )
            await db.flush()
            raise RuntimeError("sweep broke after writing")

        async def _writes(db, cid):
            db.add(
                Alert(
                    client_id=cid,
                    severity="info",
                    category="expiring",
                    title="kept",
                    message="kept",
                    entity_type="driver",
                    entity_id=3,
                )
            )
            await db.flush()
            return 1

        await _run(engine, task_id, run_id, stalled=_half_written, expiring=_writes)

        async with _session(engine) as db:
            titles = sorted(
                (
                    await db.exec(
                        select(Alert.title).where(Alert.client_id == client_id)
                    )
                ).all()
            )
            run = await db.get(ScheduledTaskRun, run_id)
        assert titles == ["CDL expiring", "kept"]
        assert run.status == RunStatus.success, run.error_message

    async def test_a_sweep_failing_at_the_database_spares_the_next(self, engine):
        """On PostgreSQL a failed statement aborts the whole transaction; the
        savepoint is what lets the next sweep, and the final commit, run."""
        from sqlalchemy import text

        client_id, task_id, run_id = await _scan_task(engine)

        async def _bad_sql(db, cid):
            await db.execute(text("SELECT * FROM no_such_table"))
            return 1

        async def _writes(db, cid):
            db.add(
                Alert(
                    client_id=cid,
                    severity="info",
                    category="expiring",
                    title="after the failure",
                    message="after the failure",
                    entity_type="driver",
                    entity_id=4,
                )
            )
            await db.flush()
            return 4

        await _run(engine, task_id, run_id, stalled=_bad_sql, expiring=_writes)

        async with _session(engine) as db:
            titles = sorted(
                (
                    await db.exec(
                        select(Alert.title).where(Alert.client_id == client_id)
                    )
                ).all()
            )
            run = await db.get(ScheduledTaskRun, run_id)
        assert titles == ["CDL expiring", "after the failure"]
        assert run.status == RunStatus.success, run.error_message
        assert run.output_data["expiring_documents"] == 4


class TestTheOverdueDisputeSweep:
    """ENG-628: past-due disputes ride along with the scan like the others."""

    async def test_it_runs_with_the_scan_and_its_count_is_reported(self, engine):
        client_id, task_id, run_id = await _scan_task(engine)
        overdue = AsyncMock(return_value=3)

        # ``create=True``: the pin may predate the sweep, which the scan resolves
        # by ``getattr`` and skips; patched in, it is what a released core runs.
        with patch(
            "fleetmule_core.services.readiness_sweeps.follow_up_overdue_disputes",
            overdue,
            create=True,
        ):
            await _run(
                engine,
                task_id,
                run_id,
                stalled=AsyncMock(return_value=0),
                expiring=AsyncMock(return_value=0),
            )

        overdue.assert_awaited_once()
        assert overdue.await_args.args[1] == client_id
        async with _session(engine) as db:
            run = await db.get(ScheduledTaskRun, run_id)
        assert run.status == RunStatus.success, run.error_message
        assert run.output_data["overdue_disputes"] == 3

    async def test_its_failure_spares_the_scan_and_the_other_sweeps(self, engine):
        client_id, task_id, run_id = await _scan_task(engine)
        expiring = AsyncMock(return_value=1)

        with patch(
            "fleetmule_core.services.readiness_sweeps.follow_up_overdue_disputes",
            AsyncMock(side_effect=RuntimeError("sweep broke")),
            create=True,
        ):
            logs = await _run(
                engine,
                task_id,
                run_id,
                stalled=AsyncMock(return_value=0),
                expiring=expiring,
            )

        async with _session(engine) as db:
            run = await db.get(ScheduledTaskRun, run_id)
        assert run.status == RunStatus.success, run.error_message
        assert run.output_data["overdue_disputes"] == 0
        assert run.output_data["expiring_documents"] == 1
        failures = [e for e in logs if e["event"] == "compliance_scan_sweeps_failed"]
        assert [(e["client_id"], e["sweep"]) for e in failures] == [
            (client_id, "overdue_disputes")
        ]
