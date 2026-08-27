"""The worker settles the run record it was given, whatever happens to the run.

A row that says *running* forever is worse than no row at all: the permit page
pins a spinner to a request that finished, and the duplicate guard refuses the
carrier's next legitimate attempt. So the two hooks the browser task wraps
itself in — claim on entry, settle on exit — are tested against every way the
task can end, including the ones that produce no result at all.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import (
    PermitRun,
    PermitRunSource,
    PermitRunStatus,
    PermitType,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

_PATCH_DB = "src.workers.tasks.permit_automation.get_async_db"


async def _carrier_and_vehicle(db: AsyncSession, usdot: str):
    carrier = Client(
        name="Run Lifecycle Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    vehicle = Vehicle(
        client_id=carrier.id,
        vin="LIFECYCLE00000001",
        unit_number="1058",
        year=2020,
        make="Freightliner",
        model="Cascadia",
        license_plate="V486031",
        license_plate_state="OH",
    )
    await vehicle.save(db)
    return carrier, vehicle


@asynccontextmanager
async def _session(db: AsyncSession):
    yield db


# The two entry points that carry out a permit acquisition. Both must open a
# run record and settle it, and neither can be covered by exercising the other:
# the retry drives `_get_document_browser` directly instead of dispatching the
# browser task, which is exactly how it missed this bookkeeping to begin with.
ACQUISITION_ENTRY_POINTS = [
    ("src.workers.tasks.permit_automation", "get_permit_document_browser"),
    ("src.workers.tasks.permit_retry", "_run_permit_retry"),
]


def _function_ast(module_name: str, func_name: str) -> ast.FunctionDef:
    """The named function's AST, unwrapped from any Celery task binding."""
    module = importlib.import_module(module_name)
    target = getattr(module, func_name)
    target = getattr(target, "run", target)
    source = textwrap.dedent(inspect.getsource(target))
    tree = ast.parse(source)
    node = tree.body[0]
    assert isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    return node


def _called_names(node: ast.AST) -> set[str]:
    return {
        child.func.id
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    }


class TestEveryAcquisitionKeepsItsRecord:
    """Structural, because the failure is silent and the tests are not.

    Delete either hook and nothing goes red: the endpoint still writes its
    row, the unit tests still exercise the hooks directly, and the only
    symptom is a permit page that spins forever on a run that finished — the
    original bug, reintroduced. So the wiring is asserted on the source.
    """

    @pytest.mark.parametrize(("module", "func"), ACQUISITION_ENTRY_POINTS)
    def test_it_opens_a_run_record(self, module, func):
        assert "_open_run_record" in _called_names(_function_ast(module, func)), (
            f"{func} carries out a permit acquisition without recording a run, "
            "so nothing outside the caller can see it is happening."
        )

    @pytest.mark.parametrize(("module", "func"), ACQUISITION_ENTRY_POINTS)
    def test_it_settles_the_record_in_a_finally(self, module, func):
        """Presence is not enough. Settled anywhere but a `finally` and the
        paths that skip it are precisely the ones that leave a run claiming to
        run forever — a raised exception, or an early return on failure."""
        node = _function_ast(module, func)
        settled_in_finally = any(
            "_close_run_record" in _called_names(handler)
            for child in ast.walk(node)
            if isinstance(child, ast.Try)
            for handler in child.finalbody
        )
        assert settled_in_finally, (
            f"{func} does not settle its run record from a `finally`, so a "
            "failure partway through leaves the run marked running until the "
            "staleness cutoff catches it."
        )


class TestStalenessWindow:
    async def test_the_running_cutoff_outlives_the_worker_s_own_hard_limit(self):
        """Read off the task rather than restated as a number: if someone
        raises the worker's time limit past the cutoff, a run still holding a
        browser session open would be declared abandoned — and, worse, a
        second request for it let through while the first is mid-enrolment.
        """
        from src.services.permit_run_service import RUNNING_STALE_AFTER
        from src.workers.tasks.permit_automation import get_permit_document_browser

        hard_limit = get_permit_document_browser.time_limit
        assert hard_limit, "the task has no hard limit — this test proves nothing"
        assert RUNNING_STALE_AFTER > timedelta(seconds=hard_limit)

    async def test_a_queued_run_outlives_several_full_length_jobs_ahead_of_it(self):
        """The `permits` queue is one solo worker shared with clearinghouse, so
        a queued run's wait is set by the jobs ahead of it, not by its own
        work. Measuring it on the running clock fails it while its message is
        still in the broker — and a false failure is the expensive direction:
        the row stops blocking, the user re-orders, and both messages
        eventually run. Two enrolments, two charges.
        """
        from src.services.permit_run_service import (
            QUEUED_STALE_AFTER,
            RUNNING_STALE_AFTER,
        )
        from src.workers.tasks.permit_automation import get_permit_document_browser

        hard_limit = get_permit_document_browser.time_limit
        assert QUEUED_STALE_AFTER > RUNNING_STALE_AFTER
        # Several full-length jobs ahead of this one is the ordinary case for a
        # carrier ordering a handful of vehicles, or for a renewal sweep.
        assert QUEUED_STALE_AFTER > timedelta(seconds=hard_limit) * 10

    async def test_a_long_queued_run_is_still_active_and_still_blocks_a_duplicate(
        self, db: AsyncSession
    ):
        """The bug this split exists for, end to end."""
        from src.services.permit_run_service import (
            RUNNING_STALE_AFTER,
            find_active_run,
            start_permit_run,
        )

        carrier, vehicle = await _carrier_and_vehicle(db, "9960020")
        waiting = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.queued,
            source=PermitRunSource.web,
        )
        await waiting.save(db)
        # Long past the running cutoff, still inside the queued one.
        waiting.created_at = (
            datetime.now(UTC) - RUNNING_STALE_AFTER - timedelta(minutes=30)
        )
        await waiting.save(db)

        still_active = await find_active_run(
            db, vehicle_id=vehicle.id, permit_type=PermitType.kentucky
        )
        assert still_active is not None, (
            "a queued run was declared abandoned on the running clock; the "
            "next request will enrol and charge a second time"
        )
        assert still_active.id == waiting.id

        run, created = await start_permit_run(
            db,
            carrier_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            source=PermitRunSource.agent,
        )
        assert created is False
        assert run.id == waiting.id

    async def test_a_running_run_is_measured_from_when_it_started(
        self, db: AsyncSession
    ):
        """Not from enqueue — otherwise a job that waited in the broker is
        declared dead the moment it finally gets to work."""
        from src.services.permit_run_service import (
            RUNNING_STALE_AFTER,
            find_active_run,
        )

        carrier, vehicle = await _carrier_and_vehicle(db, "9960021")
        run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await run.save(db)
        run.created_at = datetime.now(UTC) - RUNNING_STALE_AFTER - timedelta(hours=2)
        run.started_at = datetime.now(UTC) - timedelta(minutes=1)
        await run.save(db)

        found = await find_active_run(
            db, vehicle_id=vehicle.id, permit_type=PermitType.kentucky
        )
        assert found is not None and found.id == run.id

    async def test_a_run_that_started_too_long_ago_is_abandoned(self, db: AsyncSession):
        """The other direction: the running clock must still expire a run whose
        worker died, however recently the row was created."""
        from src.services.permit_run_service import (
            RUNNING_STALE_AFTER,
            find_active_run,
        )

        carrier, vehicle = await _carrier_and_vehicle(db, "9960022")
        run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await run.save(db)
        run.started_at = datetime.now(UTC) - RUNNING_STALE_AFTER - timedelta(minutes=1)
        await run.save(db)

        assert (
            await find_active_run(
                db, vehicle_id=vehicle.id, permit_type=PermitType.kentucky
            )
            is None
        )

    async def test_expiry_says_which_of_the_two_failures_happened(
        self, db: AsyncSession
    ):
        """A run that never started did not touch the portal and is safe to
        place again; one that started may have enrolled the vehicle before it
        died. The operator can act on the difference, so the record has to
        carry it."""
        from src.services.permit_run_service import (
            QUEUED_STALE_AFTER,
            RUNNING_STALE_AFTER,
            expire_stale_permit_runs,
        )

        carrier, vehicle = await _carrier_and_vehicle(db, "9960023")

        never_started = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.queued,
            source=PermitRunSource.web,
        )
        await never_started.save(db)
        never_started.created_at = (
            datetime.now(UTC) - QUEUED_STALE_AFTER - timedelta(minutes=1)
        )
        await never_started.save(db)

        died_mid_run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await died_mid_run.save(db)
        died_mid_run.started_at = (
            datetime.now(UTC) - RUNNING_STALE_AFTER - timedelta(minutes=1)
        )
        await died_mid_run.save(db)

        assert await expire_stale_permit_runs(db) == 2
        await db.refresh(never_started)
        await db.refresh(died_mid_run)

        assert never_started.status == PermitRunStatus.failed
        assert "never sent to the portal" in never_started.error_message
        assert died_mid_run.status == PermitRunStatus.failed
        assert "may or may not have reached the portal" in died_mid_run.error_message

    async def test_the_sweep_closes_exactly_what_readers_stopped_believing(
        self, db: AsyncSession
    ):
        """The sweep's predicate is the complement of the readers', derived
        rather than restated. Pinned because the two drifting apart is silent
        in both directions: a sweep that lags leaves rows lying about their
        state, and one that runs ahead fails a run the caller is about to be
        handed.
        """
        from src.services import permit_run_service

        carrier, vehicle = await _carrier_and_vehicle(db, "9960024")
        for permit_type, status_, created_delta, started_delta in [
            # (still believed?) queued, young → yes
            (PermitType.kentucky, PermitRunStatus.queued, timedelta(minutes=1), None),
            # queued, past the queued cutoff → no
            (
                PermitType.new_mexico,
                PermitRunStatus.queued,
                permit_run_service.QUEUED_STALE_AFTER + timedelta(minutes=1),
                None,
            ),
            # running, started recently → yes
            (
                PermitType.new_york,
                PermitRunStatus.running,
                timedelta(hours=20),
                timedelta(minutes=1),
            ),
            # running, started too long ago → no
            (
                PermitType.oregon,
                PermitRunStatus.running,
                timedelta(minutes=30),
                permit_run_service.RUNNING_STALE_AFTER + timedelta(minutes=1),
            ),
        ]:
            run = PermitRun(
                client_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type=permit_type,
                status=status_,
                source=PermitRunSource.web,
            )
            await run.save(db)
            run.created_at = datetime.now(UTC) - created_delta
            if started_delta is not None:
                run.started_at = datetime.now(UTC) - started_delta
            await run.save(db)

        believed = {
            r.permit_type
            for r in await permit_run_service.active_permit_runs(
                db, carrier_id=carrier.id
            )
        }
        closed_count = await permit_run_service.expire_stale_permit_runs(db)

        assert believed == {PermitType.kentucky, PermitType.new_york}
        assert closed_count == 2, (
            "the sweep and the readers disagree about which rows are live"
        )
        assert (
            await permit_run_service.active_permit_runs(db, carrier_id=carrier.id) != []
        )


class TestOpenRunRecord:
    async def test_adopts_the_run_the_api_already_created(self, db: AsyncSession):
        """The common path: a user asked, the endpoint claimed the run, the
        worker picks it up. Exactly one row must exist afterwards."""
        from src.workers.tasks.permit_automation import _open_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960001")
        existing = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.queued,
            source=PermitRunSource.agent,
            celery_task_id="task-abc",
        )
        await existing.save(db)

        with patch(_PATCH_DB, lambda: _session(db)):
            run_id = await _open_run_record(
                carrier_id=carrier.id,
                permit_type="kentucky",
                vehicle_id=vehicle.id,
                user_id=1,
                task_id="task-abc",
                auto_retry=False,
            )

        assert run_id == existing.id
        await db.refresh(existing)
        assert existing.status == PermitRunStatus.running
        assert existing.started_at is not None
        # The source the request actually came from must survive: the worker
        # adopting a row is not evidence the system started it.
        assert existing.source == PermitRunSource.agent

        rows = (await db.execute(select(PermitRun))).scalars().all()
        assert len(rows) == 1

    async def test_creates_a_run_when_the_worker_dispatched_itself(
        self, db: AsyncSession
    ):
        """The post-payment re-fetch and the duplicate-enrollment resync send
        the task straight from a worker, so no endpoint claimed a row. Those
        runs are just as visible on the permit page as any other."""
        from src.workers.tasks.permit_automation import _open_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960002")

        with patch(_PATCH_DB, lambda: _session(db)):
            run_id = await _open_run_record(
                carrier_id=carrier.id,
                permit_type="new_mexico",
                vehicle_id=vehicle.id,
                user_id=0,
                task_id="task-self-dispatched",
                auto_retry=False,
            )

        assert run_id is not None
        run = await db.get(PermitRun, run_id)
        assert run.source == PermitRunSource.system
        assert run.status == PermitRunStatus.running
        assert run.celery_task_id == "task-self-dispatched"
        assert run.requested_by is None

    async def test_records_the_task_id_on_a_run_that_never_got_one(
        self, db: AsyncSession
    ):
        """The API commits the run before it dispatches. A write that fails
        between those two steps leaves a run with no task id, and this is the
        only place left that can tie the two back together."""
        from src.workers.tasks.permit_automation import _open_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960006")
        orphan = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.queued,
            source=PermitRunSource.web,
            celery_task_id=None,
        )
        await orphan.save(db)

        with patch(_PATCH_DB, lambda: _session(db)):
            run_id = await _open_run_record(
                carrier_id=carrier.id,
                permit_type="kentucky",
                vehicle_id=vehicle.id,
                user_id=1,
                task_id="task-late",
                auto_retry=False,
            )

        assert run_id == orphan.id
        await db.refresh(orphan)
        assert orphan.celery_task_id == "task-late"
        assert orphan.status == PermitRunStatus.running

        rows = (await db.execute(select(PermitRun))).scalars().all()
        assert len(rows) == 1

    async def test_bookkeeping_failure_does_not_stop_the_permit(self, db: AsyncSession):
        """A permit is worth more than its audit row. If the record cannot be
        written the task must still run, unrecorded."""
        from src.workers.tasks.permit_automation import _open_run_record

        @asynccontextmanager
        async def _broken():
            raise RuntimeError("database is on fire")
            yield  # pragma: no cover

        with patch(_PATCH_DB, _broken):
            run_id = await _open_run_record(
                carrier_id=1,
                permit_type="kentucky",
                vehicle_id=1,
                user_id=1,
                task_id="task-x",
                auto_retry=False,
            )

        assert run_id is None


class TestCloseRunRecord:
    async def test_success_lands_succeeded(self, db: AsyncSession):
        from src.workers.tasks.permit_automation import _close_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960003")
        run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await run.save(db)

        with patch(_PATCH_DB, lambda: _session(db)):
            await _close_run_record(run.id, {"success": True, "document_id": 7})

        await db.refresh(run)
        assert run.status == PermitRunStatus.succeeded
        assert run.finished_at is not None
        assert run.error_message is None

    async def test_failure_lands_failed_with_the_one_line_headline(
        self, db: AsyncSession
    ):
        """``error_message`` is rendered to the operator, so it takes the
        summary's title and never a raw exception string."""
        from src.workers.tasks.permit_automation import _close_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960004")
        run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_york,
            status=PermitRunStatus.running,
            source=PermitRunSource.agent,
        )
        await run.save(db)

        failure = {
            "title": "New York OSCAR did not respond",
            "detail": "The portal timed out while loading the credentials page.",
            "category": "portal_unavailable",
            "portal_issue": True,
        }

        with patch(_PATCH_DB, lambda: _session(db)):
            await _close_run_record(
                run.id, {"success": False, "error": "timeout", "failure": failure}
            )

        await db.refresh(run)
        assert run.status == PermitRunStatus.failed
        assert run.error_message == "New York OSCAR did not respond"
        assert run.failure_summary == failure

    async def test_a_task_that_produced_nothing_is_recorded_as_failed(
        self, db: AsyncSession
    ):
        """The `finally` path: the task died before assigning a result. That
        is a failure, and leaving the row `running` would strand the vehicle's
        portal behind the duplicate guard until the staleness cutoff."""
        from src.workers.tasks.permit_automation import _close_run_record

        carrier, vehicle = await _carrier_and_vehicle(db, "9960005")
        run = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await run.save(db)

        with patch(_PATCH_DB, lambda: _session(db)):
            await _close_run_record(run.id, {})

        await db.refresh(run)
        assert run.status == PermitRunStatus.failed
        assert run.finished_at is not None
        assert run.error_message

    async def test_unrecorded_run_closes_without_error(self, db: AsyncSession):
        """``_open_run_record`` returning None must not make the `finally`
        blow up and mask whatever the task was already failing with."""
        from src.workers.tasks.permit_automation import _close_run_record

        await _close_run_record(None, {"success": True})


class TestStaleRunSweep:
    """The beat sweep exists for the stored record, not for the readers.

    Readers already apply the freshness cutoff, so a stale row blocks nothing.
    What it would do unswept is sit claiming to be running forever, making
    every later count of how permit requests turned out wrong by however many
    workers have died.
    """

    async def test_sweeps_runs_past_the_cutoff_and_leaves_the_rest(
        self, db: AsyncSession
    ):
        from src.services.permit_run_service import expire_stale_permit_runs

        carrier, vehicle = await _carrier_and_vehicle(db, "9960007")
        old = datetime.now(UTC) - PermitRun.STALE_AFTER - timedelta(minutes=1)

        abandoned = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        )
        await abandoned.save(db)
        abandoned.created_at = old
        await abandoned.save(db)

        fresh = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitRunStatus.running,
            source=PermitRunSource.agent,
        )
        await fresh.save(db)

        finished = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_york,
            status=PermitRunStatus.succeeded,
            source=PermitRunSource.web,
            finished_at=datetime.now(UTC),
        )
        await finished.save(db)
        finished.created_at = old
        await finished.save(db)

        expired = await expire_stale_permit_runs(db)

        assert expired == 1
        await db.refresh(abandoned)
        await db.refresh(fresh)
        await db.refresh(finished)
        assert abandoned.status == PermitRunStatus.failed
        assert abandoned.finished_at is not None
        assert abandoned.error_message
        # An old row that already reached a terminal state is not touched —
        # sweeping it would overwrite a real outcome with a guess.
        assert finished.status == PermitRunStatus.succeeded
        # A run that is still within its window is still running.
        assert fresh.status == PermitRunStatus.running

    async def test_sweep_is_a_no_op_when_nothing_is_stale(self, db: AsyncSession):
        from src.services.permit_run_service import expire_stale_permit_runs

        carrier, vehicle = await _carrier_and_vehicle(db, "9960008")
        await PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.web,
        ).save(db)

        assert await expire_stale_permit_runs(db) == 0

    async def test_the_batch_is_bounded_and_drains_over_calls(
        self, db: AsyncSession, monkeypatch
    ):
        """A first sweep after a long outage must not load every run ever
        abandoned into memory at once — and must still finish the job across
        the sweeps that follow."""
        from src.services import permit_run_service
        from src.services.permit_run_service import expire_stale_permit_runs

        carrier, _vehicle = await _carrier_and_vehicle(db, "9960009")
        old = datetime.now(UTC) - PermitRun.STALE_AFTER - timedelta(minutes=1)
        batch = 2
        monkeypatch.setattr(permit_run_service, "EXPIRE_BATCH_SIZE", batch)

        for index in range(2 * batch):
            vehicle = Vehicle(
                client_id=carrier.id,
                vin=f"BATCH00000000{index:04d}",
                unit_number=f"B{index}",
            )
            await vehicle.save(db)
            run = PermitRun(
                client_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type=PermitType.kentucky,
                status=PermitRunStatus.running,
                source=PermitRunSource.web,
            )
            await run.save(db)
            run.created_at = old
            await run.save(db)

        assert await expire_stale_permit_runs(db) == batch
        assert await expire_stale_permit_runs(db) == batch
        assert await expire_stale_permit_runs(db) == 0


class TestClaimingUnderContention:
    """The `IntegrityError` branch of `start_permit_run`.

    It is the branch that actually enforces one-run-at-a-time, and the one
    that never executes in ordinary use — so it is only ever exercised here.

    These two tests use their own engine and session rather than the shared
    ``db`` fixture. That fixture isolates tests by wrapping each one in an
    outer transaction it rolls back at the end, and the code under test calls
    ``rollback()`` itself when the insert loses — which would discard the
    fixture's own setup and leak committed rows into the next test. In
    production each request owns its session, so rolling back is exactly
    right; it is only the sharing that breaks.
    """

    @pytest_asyncio.fixture()
    async def own_db(self):
        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            connect_args={"check_same_thread": False},
        )
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        session = AsyncSession(bind=engine, expire_on_commit=False)
        try:
            yield session
        finally:
            await session.close()
            await engine.dispose()

    async def test_losing_the_insert_returns_the_run_that_won(self, own_db):
        """Two callers claim at once. The loser must be handed the winner's
        run, not an error and not a second run — the whole point is that the
        vehicle is enrolled and charged once."""
        from src.services import permit_run_service
        from src.services.permit_run_service import start_permit_run

        carrier, vehicle = await _carrier_and_vehicle(own_db, "9960010")
        winner = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.agent,
        )
        await winner.save(own_db)

        # Blind every *pre-insert* read, as it would be for a caller that read
        # before the winner's insert committed, and let the post-conflict read
        # see reality. `start_permit_run` reads once before each insert and
        # once after a failed one, so those alternate: odd calls are the blind
        # ones. Blinding only the first would let the claim recover on its
        # second pass without ever taking the branch this test is about — and
        # the test would then pass with that branch deleted.
        real_find = permit_run_service.find_active_run
        reads = {"n": 0}

        async def blind_pre_insert_reads(*args, **kwargs):
            reads["n"] += 1
            if reads["n"] % 2 == 1:
                return None
            return await real_find(*args, **kwargs)

        permit_run_service.find_active_run = blind_pre_insert_reads
        try:
            run, created = await start_permit_run(
                own_db,
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type=PermitType.kentucky,
                source=PermitRunSource.web,
            )
        finally:
            permit_run_service.find_active_run = real_find

        assert created is False
        assert reads["n"] == 2, "the winner must be found by the post-conflict read"
        assert run.id == winner.id
        assert run.source == PermitRunSource.agent

        rows = (await own_db.execute(select(PermitRun))).scalars().all()
        assert len(rows) == 1, "the loser must not have inserted a second run"

    async def test_a_winner_that_finishes_mid_race_lets_the_claim_through(self, own_db):
        """The rare second outcome: the run that blocked the insert reaches a
        terminal state before it can be read back. There is then nothing
        running to hand over, and failing the request would be wrong — the
        claim is retried instead, which is what stops this surfacing as a 500
        on a request that should simply have succeeded."""
        from src.services import permit_run_service
        from src.services.permit_run_service import start_permit_run

        carrier, vehicle = await _carrier_and_vehicle(own_db, "9960011")
        blocker = PermitRun(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitRunStatus.running,
            source=PermitRunSource.agent,
        )
        await blocker.save(own_db)

        real_find = permit_run_service.find_active_run
        reads = {"n": 0}

        async def find_then_finish(*args, **kwargs):
            reads["n"] += 1
            if reads["n"] == 1:
                return None
            if reads["n"] == 2:
                # The blocker finishes in the instant between our insert
                # failing and this read, leaving nothing to hand back.
                blocker.status = PermitRunStatus.succeeded
                blocker.finished_at = datetime.now(UTC)
                await blocker.save(own_db)
                return None
            return await real_find(*args, **kwargs)

        permit_run_service.find_active_run = find_then_finish
        try:
            run, created = await start_permit_run(
                own_db,
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type=PermitType.kentucky,
                source=PermitRunSource.web,
            )
        finally:
            permit_run_service.find_active_run = real_find

        assert created is True, "the retry must succeed rather than surface a 500"
        assert run.id != blocker.id
        assert run.status == PermitRunStatus.queued
