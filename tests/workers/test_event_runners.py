"""The two things that execute an event-driven run.

``event_handler_runner`` runs a named Python function; ``event_agent_runner``
wakes the orchestrator. They are separate on purpose — only one of them costs a
carrier's AI allowance — and they share ``headless_run`` for the questions where
two answers would be one too many.

What is tested hardest here is the *failure* path, because it is the one nobody
sees until it matters. A run row is written twice: ``running`` when the work
starts and a terminal status when it ends, and the second write has to survive
the thing it is reporting on. When the work fails *at the database* the session
it shares is left needing a rollback, so an ``except`` clause that writes the
status without recovering first raises ``PendingRollbackError`` out of
``commit()`` — leaving a run stuck at ``running``, the real error replaced by
SQLAlchemy's complaint about it, and nothing on the automations page.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import fleetmule_core.models  # noqa: F401 — registers every table on the metadata
import pytest
import pytest_asyncio
from celery.exceptions import Retry, SoftTimeLimitExceeded
from fleetmule_agents import NeedsHuman
from fleetmule_agents.unattended import Done as DoneOutcome

# Skipped, not a collection error, while the ``fleetmule-core`` pin predates
# the release carrying these models — which is the window this repo ships into
# by design (the code under test guards for it too). A module-scope
# ``from fleetmule_core... import`` there is not one skipped file: pytest
# aborts the *entire run* on a collection error, so nobody can run any of the
# suite until the pin moves.
pytest.importorskip(
    "fleetmule_core.models.domain_event",
    reason="fleetmule-core pin predates the domain-event outbox",
)
pytest.importorskip(
    "fleetmule_core.models.candidate_step_state",
    reason="fleetmule-core pin predates candidate_step_states",
)

from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    TriggeredBy,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers import headless_run, run_failure
from src.workers.tasks import event_agent_runner, event_handler_runner
from tests.conftest import requires_agent_policy_core
from tests.workers.unattended_stub import (
    REPORT,
    fake_molly,
    request_of,
    turn_done,
    turn_failed,
)

_seq = itertools.count(66_000_001)


@pytest_asyncio.fixture
async def db():
    """A session that owns its transaction, like the real worker's.

    The shared ``db`` fixture binds to an already-begun ``Connection`` so the
    whole test can be unwound at teardown. Under that scheme an explicit
    mid-test ``rollback()`` unwinds the *entire* outer transaction — including
    the carrier, task and run committed during setup — which is the opposite
    of what production does and would make the failure tests below pass for
    the wrong reason, or fail for one.

    Bound to the engine instead, matching ``get_async_db()``: ``commit()`` is
    durable and ``rollback()`` undoes only the work since the last one. Same
    reasoning, and the same shape, as ``sqlmodel_db`` in
    ``tests/integration/test_automation_document_ai_backfill.py``.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session

    await engine.dispose()


_HANDLER_CONFIG = {
    "catalog_key": "hiring_step_blocked_post",
    "handler": "hiring_step_blocked_post",
    "event_types": ["hiring_step_blocked"],
    "entity_types": ["driver"],
    "mode": "deterministic",
}

_LLM_CONFIG = {
    "catalog_key": "screening_verdict_summary",
    "event_types": ["screening_complete"],
    "entity_types": ["driver"],
    "mode": "llm",
    "autonomy": "report_only",
}


async def _carrier(db: AsyncSession, *, deleted: bool = False) -> Carrier:
    carrier = Carrier(
        name="Runners LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
        settings={"assistant": {"event_agents_enabled": True}},
    )
    if deleted:
        from datetime import UTC, datetime

        carrier.deleted_at = datetime.now(UTC)
    await carrier.save(db)
    return carrier


async def _owner(db: AsyncSession, carrier: Carrier) -> User:
    """An active ``carrier_owner``, which is who a seeded trigger runs as."""
    role = (
        await db.exec(
            select(CarrierRole).where(col(CarrierRole.name) == "carrier_owner")
        )
    ).first()
    if role is None:
        role = CarrierRole(name="carrier_owner", description="owner")
        await role.save(db)
    user = User(
        email=f"owner{next(_seq)}@example.com",
        hashed_password="x",
        first_name="Olive",
        last_name="Owner",
        role=UserRole.manager,
        is_active=True,
    )
    await user.save(db)
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)
    return user


async def _setup(
    db: AsyncSession, *, config: dict | None = None, carrier: Carrier | None = None
) -> tuple[Carrier, ScheduledTask, DomainEvent, ScheduledTaskRun]:
    carrier = carrier or await _carrier(db)
    task = ScheduledTask(
        client_id=carrier.id,
        name="trigger",
        task_type=ScheduledTaskType.event_agent,
        status=ScheduledTaskStatus.active,
        config=config or _HANDLER_CONFIG,
    )
    await task.save(db)
    event = DomainEvent(
        client_id=carrier.id,
        event_type=(config or _HANDLER_CONFIG)["event_types"][0],
        entity_type="driver",
        entity_id=1,
        entity_name="Dana Candidate",
    )
    await event.save(db)
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=carrier.id,
        status=RunStatus.pending,
        triggered_by=TriggeredBy.event,
        trigger_event_id=event.id,
    )
    await run.save(db)
    await db.commit()
    return carrier, task, event, run


def _db_ctx(db: AsyncSession):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx


async def _enable_molly(db: AsyncSession, carrier: Carrier) -> User:
    """What enabling the autonomy policy grants: Molly, with her role, on *carrier*.

    This module's engine is unseeded, so the global role the seed would create
    is created here; ``ensure_molly_membership`` refuses to invent it.
    """
    from fleetmule_core.services.agent_identity_service import (  # noqa: PLC0415
        MOLLY_SERVICE_ROLE,
        ensure_molly_membership,
    )

    await CarrierRole(name=MOLLY_SERVICE_ROLE, description="Molly").save(db)
    return await ensure_molly_membership(db, carrier.id)


async def _drive_llm_run(
    db: AsyncSession,
    task: ScheduledTask,
    run: ScheduledTaskRun,
    event: DomainEvent,
    end=None,
):
    """Run an LLM trigger through ``_execute``; the run row and the deps it built.

    Only Molly's one ``run_unattended`` call and the credit check are stubbed
    (CS-20). Identity - the owner stand-in, the preflight's membership check and
    the Molly resolver - runs against the session, and the deps are the ones the
    runner built (``None`` when it never reached Molly).
    """
    molly = fake_molly(end if end is not None else turn_done())

    with (
        patch.object(event_agent_runner, "get_async_db", _db_ctx(db)),
        patch.object(event_agent_runner, "get_unattended_molly", return_value=molly),
        patch("src.workers.agent_support.ensure_worker_agents_configured"),
        patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new_callable=AsyncMock,
            return_value=(True, 0, 500_000),
        ),
    ):
        assert await event_agent_runner._execute(task.id, run.id, event.id) is True

    await db.refresh(run)
    awaited = molly.run_unattended.await_args
    return run, (awaited.args[0].deps if awaited is not None else None)


class TestDeterministicRunner:
    async def test_success_records_what_the_handler_did(self, db: AsyncSession):
        _c, task, event, run = await _setup(db)

        async def _handler(_db, _ctx):
            return {"created": 1}

        with (
            patch.object(event_handler_runner, "get_async_db", _db_ctx(db)),
            patch.dict(
                "src.workers.tasks.event_handlers.EVENT_HANDLERS",
                {"hiring_step_blocked_post": _handler},
            ),
        ):
            assert (
                await event_handler_runner._execute(task.id, run.id, event.id) is True
            )

        await db.refresh(run)
        assert run.status is RunStatus.success
        assert run.output_data["event_id"] == event.id
        assert run.output_data["created"] == 1
        # The line a person reads on the automations page.
        assert run.output_text == "hiring_step_blocked_post: 1 created."
        assert run.duration_ms is not None

    async def test_missing_rows_report_not_visible_rather_than_failing(
        self, db: AsyncSession
    ):
        """The relay enqueues before it commits, so arriving early is normal."""
        _c, task, event, run = await _setup(db)
        with patch.object(event_handler_runner, "get_async_db", _db_ctx(db)):
            assert (
                await event_handler_runner._execute(task.id, 9_999_999, event.id)
                is False
            )

    async def test_a_run_somebody_already_took_is_not_run_again(self, db: AsyncSession):
        _c, task, event, run = await _setup(db)
        run.status = RunStatus.success
        db.add(run)
        await db.commit()

        called = False

        async def _handler(_db, _ctx):
            nonlocal called
            called = True
            return {}

        with (
            patch.object(event_handler_runner, "get_async_db", _db_ctx(db)),
            patch.dict(
                "src.workers.tasks.event_handlers.EVENT_HANDLERS",
                {"hiring_step_blocked_post": _handler},
            ),
        ):
            assert (
                await event_handler_runner._execute(task.id, run.id, event.id) is True
            )
        assert called is False

    async def test_soft_deleted_carrier_fails_the_run_legibly(self, db: AsyncSession):
        carrier = await _carrier(db, deleted=True)
        _c, task, event, run = await _setup(db, carrier=carrier)
        with patch.object(event_handler_runner, "get_async_db", _db_ctx(db)):
            assert (
                await event_handler_runner._execute(task.id, run.id, event.id) is True
            )
        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert run.error_message == "Carrier is no longer active."

    async def test_handler_this_deploy_cannot_run_says_so(self, db: AsyncSession):
        """Reachable in the window between the fm-core release and this one."""
        _c, task, event, run = await _setup(
            db, config={**_HANDLER_CONFIG, "handler": "hiring_step_blocked_post"}
        )
        with (
            patch.object(event_handler_runner, "get_async_db", _db_ctx(db)),
            patch.dict(
                "src.workers.tasks.event_handlers.EVENT_HANDLERS", {}, clear=True
            ),
        ):
            assert (
                await event_handler_runner._execute(task.id, run.id, event.id) is True
            )
        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert "hiring_step_blocked_post" in run.error_message

    async def test_a_handler_that_fails_at_the_database_still_records_why(
        self, db: AsyncSession
    ):
        """The regression this file exists for.

        A handler that trips a constraint leaves the session needing a
        rollback. Writing the failure straight onto it raises
        ``PendingRollbackError`` out of ``commit()`` instead: the run stays at
        ``running`` until the zombie reaper finds it, and the error that caused
        it is replaced by SQLAlchemy's complaint about the error.
        """
        _c, task, event, run = await _setup(db)

        async def _handler(_db, _ctx):
            # Exactly what a second insert against ``uq_run_per_task_event``
            # does — the handlers write dedup-keyed rows, so this is the
            # ordinary way for one to fail, not an exotic one.
            _db.add(
                ScheduledTaskRun(
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    status=RunStatus.pending,
                    triggered_by=TriggeredBy.event,
                    trigger_event_id=event.id,
                )
            )
            await _db.flush()

        with (
            patch.object(event_handler_runner, "get_async_db", _db_ctx(db)),
            patch.dict(
                "src.workers.tasks.event_handlers.EVENT_HANDLERS",
                {"hiring_step_blocked_post": _handler},
            ),
        ):
            assert (
                await event_handler_runner._execute(task.id, run.id, event.id) is True
            )

        await db.refresh(run)
        assert run.status is RunStatus.failed, "run left stuck at running"
        assert "IntegrityError" in run.error_message
        assert run.finished_at is not None

    async def test_timeout_is_recorded_before_celery_is_told(self, db: AsyncSession):
        """Marked first, then re-raised — otherwise the row sits at running."""
        _c, task, event, run = await _setup(db)

        async def _handler(_db, _ctx):
            raise SoftTimeLimitExceeded()

        with (
            patch.object(event_handler_runner, "get_async_db", _db_ctx(db)),
            patch.dict(
                "src.workers.tasks.event_handlers.EVENT_HANDLERS",
                {"hiring_step_blocked_post": _handler},
            ),
            pytest.raises(SoftTimeLimitExceeded),
        ):
            await event_handler_runner._execute(task.id, run.id, event.id)

        await db.refresh(run)
        assert run.status is RunStatus.timeout
        assert run.error_message == "Handler exceeded its time limit."


class TestARunNoWorkerFound:
    """What becomes of a run once its runner's visibility retries are spent.

    The relay commits after it enqueues, so the row usually lands just after
    the last attempt — and then nothing would ever execute it.
    """

    @staticmethod
    async def _give_up(db: AsyncSession, task, event, run) -> None:
        with patch.object(run_failure, "get_async_db", _db_ctx(db)):
            await run_failure.fail_unexecuted_run(
                runner="event_handler",
                task_id=task.id,
                run_id=run.id,
                event_id=event.id,
                retries=3,
                delay_seconds=5,
            )

    async def test_a_run_still_pending_is_closed_and_says_why(self, db: AsyncSession):
        _c, task, event, run = await _setup(db)

        await self._give_up(db, task, event, run)

        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert run.error_message == (
            "The run row was not visible after 4 attempts over 15s."
        )
        assert run.started_at is not None
        assert run.started_at == run.finished_at
        assert run.duration_ms == 0

    async def test_a_run_a_worker_took_meanwhile_is_left_alone(self, db: AsyncSession):
        _c, task, event, run = await _setup(db)
        run.status = RunStatus.running
        db.add(run)
        await db.commit()

        await self._give_up(db, task, event, run)

        await db.refresh(run)
        assert run.status is RunStatus.running
        assert run.finished_at is None

    @pytest.mark.parametrize(
        ("runner", "module", "celery_task"),
        [
            (
                "event_handler",
                event_handler_runner,
                event_handler_runner.execute_event_handler,
            ),
            ("event_agent", event_agent_runner, event_agent_runner.execute_event_agent),
        ],
        ids=["handler", "agent"],
    )
    def test_only_the_last_attempt_closes_the_run(self, runner, module, celery_task):
        """Both sides of the retry budget, for both runners.

        Called through ``run`` under a pushed request: calling the task itself
        pushes a fresh request, which would reset ``retries`` to 0.
        """
        with (
            patch.object(module, "_execute", MagicMock()),
            patch.object(module, "run_async", return_value=False),
            patch.object(module, "fail_unexecuted_run", MagicMock()) as close,
        ):
            celery_task.push_request(retries=module._VISIBILITY_RETRIES - 1)
            try:
                with pytest.raises(Retry):
                    celery_task.run(1, 2, 3)
            finally:
                celery_task.pop_request()
            close.assert_not_called()

            celery_task.push_request(retries=module._VISIBILITY_RETRIES)
            try:
                celery_task.run(1, 2, 3)
            finally:
                celery_task.pop_request()

        close.assert_called_once_with(
            runner=runner,
            task_id=1,
            run_id=2,
            event_id=3,
            retries=module._VISIBILITY_RETRIES,
            delay_seconds=module._VISIBILITY_DELAY_SECONDS,
        )


class TestSummaryLine:
    """What the automations page says a run did has to match what it did."""

    def test_a_run_that_did_nothing_says_so(self):
        assert event_handler_runner._summarise("h", {"skipped": "no candidate"}) == (
            "h: nothing to do (no candidate)."
        )

    def test_counts_are_named(self):
        assert event_handler_runner._summarise("h", {"created": 2}) == "h: 2 created."

    def test_zero_is_not_dressed_up_as_success(self):
        assert event_handler_runner._summarise("h", {"created": 0}) == "h: 0 created."

    def test_a_result_with_no_counts_does_not_invent_one(self):
        assert event_handler_runner._summarise("h", {}) == "h: no changes."


class TestAgentRunner:
    async def test_preflight_refusal_is_worded_for_the_carrier(self, db: AsyncSession):
        """A carrier-fixable reason lands in the row the automations page shows."""
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG)

        with (
            patch.object(event_agent_runner, "get_async_db", _db_ctx(db)),
            patch.object(
                event_agent_runner,
                "get_unattended_molly",
                side_effect=AssertionError("must not run"),
            ),
            patch("src.workers.agent_support.ensure_worker_agents_configured"),
        ):
            assert await event_agent_runner._execute(task.id, run.id, event.id) is True

        await db.refresh(run)
        assert run.status is RunStatus.failed
        # No creator and no active owner on this carrier.
        assert "nobody to run as" in run.error_message

    async def test_a_paused_molly_closes_the_run_before_it_starts(
        self, db: AsyncSession
    ):
        """Nothing is configured, run or booked.

        Closed the way a coalesced run is — one instant as its start and its
        finish — so the activity feed leaves it out as work nobody did.
        """
        carrier = await _carrier(db)
        await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        with (
            patch.object(event_agent_runner, "get_async_db", _db_ctx(db)),
            patch.object(
                headless_run,
                "paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(pause_reason=None),
            ),
            patch.object(
                event_agent_runner,
                "get_unattended_molly",
                side_effect=AssertionError("must not run"),
            ),
            patch(
                "src.workers.agent_support.ensure_worker_agents_configured"
            ) as configured,
        ):
            assert await event_agent_runner._execute(task.id, run.id, event.id) is True

        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert run.error_message == (
            "Molly is paused for this carrier, so this run did not go ahead."
        )
        assert run.started_at is not None
        assert run.started_at == run.finished_at
        configured.assert_not_called()

    async def test_a_run_a_worker_had_started_keeps_that_start(self, db: AsyncSession):
        """Reclaimed from a killed worker, or a failed run redelivered.

        That work happened, so the close keeps the times it recorded — the
        activity feed would otherwise leave it out as a run nobody worked — and
        says only that it was not run again.
        """
        from datetime import UTC, datetime, timedelta

        carrier = await _carrier(db)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        started = datetime.now(UTC) - timedelta(hours=1)
        finished = started + timedelta(minutes=5)
        run.status = RunStatus.failed
        run.started_at = started
        run.finished_at = finished
        run.duration_ms = 300_000
        db.add(run)
        await db.commit()

        with patch.object(
            headless_run,
            "paused_policy",
            new_callable=AsyncMock,
            return_value=MagicMock(pause_reason=None),
        ):
            closed = await headless_run.close_run_while_paused(
                db, run, client_id=carrier.id
            )

        assert closed is True
        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert run.error_message == (
            "Molly is paused for this carrier, so it was not run again."
        )
        # SQLite drops the offset on the way back.
        assert run.started_at.replace(tzinfo=UTC) == started
        assert run.finished_at.replace(tzinfo=UTC) == finished
        assert run.duration_ms == 300_000

    async def test_a_run_closed_before_anyone_ran_it_did_not_go_ahead(
        self, db: AsyncSession
    ):
        """A start that is also its finish is a close, not work.

        A trigger that could not confirm its run was queued closes it that way,
        and a runner can still receive the run afterwards. Asked again while
        Molly is paused, it did not go ahead — it was never run — and it takes
        this instant, as any run closed unworked does.
        """
        from datetime import UTC, datetime, timedelta

        carrier = await _carrier(db)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        closed = datetime.now(UTC) - timedelta(minutes=5)
        run.status = RunStatus.failed
        run.started_at = closed
        run.finished_at = closed
        run.duration_ms = 0
        db.add(run)
        await db.commit()

        with patch.object(
            headless_run,
            "paused_policy",
            new_callable=AsyncMock,
            return_value=MagicMock(pause_reason=None),
        ):
            assert await headless_run.close_run_while_paused(
                db, run, client_id=carrier.id
            )

        await db.refresh(run)
        assert run.error_message == (
            "Molly is paused for this carrier, so this run did not go ahead."
        )
        assert run.started_at == run.finished_at
        # SQLite drops the offset on the way back.
        assert run.finished_at.replace(tzinfo=UTC) > closed
        assert run.duration_ms == 0

    async def test_the_model_path_is_the_one_that_charges_credit(
        self, db: AsyncSession
    ):
        """The single difference between the two headless callers.

        Charging the deterministic path would spend a carrier's AI allowance on
        arithmetic, so this keyword is the whole reason the parameter exists —
        and nothing else asserts it arrives.
        """
        carrier = await _carrier(db)
        owner = await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        await db.commit()

        seen: dict = {}
        real_preflight = headless_run.preflight_headless_run

        async def _spy(db_, **kwargs):
            seen.update(kwargs)
            return kwargs["user"]

        molly = fake_molly(turn_done(input_tokens=11, output_tokens=22))

        with (
            patch.object(event_agent_runner, "get_async_db", _db_ctx(db)),
            patch.object(headless_run, "preflight_headless_run", _spy),
            patch.object(
                event_agent_runner, "get_unattended_molly", return_value=molly
            ),
            patch("src.workers.agent_support.ensure_worker_agents_configured"),
        ):
            assert await event_agent_runner._execute(task.id, run.id, event.id) is True

        assert seen["charge_credits"] is True
        assert seen["client_id"] == carrier.id
        # Resolved through the real identity rule, not handed in by the test.
        assert seen["user"].id == owner.id
        assert real_preflight is headless_run.preflight_headless_run

        await db.refresh(run)
        assert run.status is RunStatus.success
        assert run.output_text == REPORT
        assert run.input_tokens == 11
        assert run.output_tokens == 22

    async def test_an_agent_failing_at_the_database_still_records_why(
        self, db: AsyncSession
    ):
        """Same recovery as the deterministic runner — an agent tool writes too."""
        carrier = await _carrier(db)
        await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        await db.commit()

        async def _spy(db_, **kwargs):
            return kwargs["user"]

        async def _fake_run(request):
            # An agent tool writing a row that collides — a failed *flush*,
            # which is what actually leaves the session needing a rollback. An
            # ``execute()`` that merely errors does not, so a test using one
            # passes with or without the recovery.
            request.deps.db.add(
                ScheduledTaskRun(
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    status=RunStatus.pending,
                    triggered_by=TriggeredBy.event,
                    trigger_event_id=event.id,
                )
            )
            await request.deps.db.flush()
            return turn_done()

        molly = MagicMock()
        molly.run_unattended = AsyncMock(side_effect=_fake_run)

        with (
            patch.object(event_agent_runner, "get_async_db", _db_ctx(db)),
            patch.object(headless_run, "preflight_headless_run", _spy),
            patch.object(
                event_agent_runner, "get_unattended_molly", return_value=molly
            ),
            patch("src.workers.agent_support.ensure_worker_agents_configured"),
        ):
            assert await event_agent_runner._execute(task.id, run.id, event.id) is True

        await db.refresh(run)
        assert run.status is RunStatus.failed, "run left stuck at running"
        assert run.error_message


class TestWhoTheRunActsAs:
    """The switch ``agent_runner`` makes, made here from the same resolver.

    ``external_user_id`` is asserted beside ``user``: it is what the REST tools
    authenticate as, so moving one without the other changes nothing Molly may
    do.
    """

    async def test_a_carrier_without_the_policy_acts_as_the_identity_it_resolved(
        self, db: AsyncSession
    ):
        """Every carrier on merge day: nobody acts as Molly, nobody is asked for."""
        carrier = await _carrier(db)
        owner = await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        run, deps = await _drive_llm_run(db, task, run, event)

        assert run.status is RunStatus.success
        assert deps.user.id == owner.id
        assert deps.external_user_id == str(owner.id)
        assert deps.metadata["requested_by_user_id"] is None
        assert deps.metadata["domain_event_id"] == event.id

    @requires_agent_policy_core
    async def test_an_opted_in_carrier_acts_as_molly_for_the_identity_it_resolved(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        owner = await _owner(db, carrier)
        molly = await _enable_molly(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        run, deps = await _drive_llm_run(db, task, run, event)

        assert run.status is RunStatus.success
        assert deps.user.id == molly.id
        assert deps.external_user_id == str(molly.id)
        assert deps.metadata["requested_by_user_id"] == owner.id

    @requires_agent_policy_core
    async def test_a_failed_identity_lookup_fails_the_run_and_never_runs_it(
        self, db: AsyncSession, monkeypatch
    ):
        """Not run as the owner stand-in instead: that is the wider authority."""
        carrier = await _carrier(db)
        await _owner(db, carrier)
        await _enable_molly(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("the database went away")

        monkeypatch.setattr(
            "fleetmule_core.services.agent_identity_service.get_molly_user", _boom
        )

        run, deps = await _drive_llm_run(db, task, run, event)

        assert deps is None
        assert run.status is RunStatus.failed
        assert run.error_message.startswith(
            "Could not determine which identity this run acts as"
        )


class TestAutonomyPrompt:
    """``report_only`` is told to the model; it is not a sandbox."""

    def test_report_only_forbids_settings_changes(self):
        text = event_agent_runner._prefix(
            event_type="screening_complete", entity_name="Dana", autonomy="report_only"
        )
        assert "about Dana" in text
        assert "must not change carrier settings" in text

    def test_acting_mode_drops_only_that_clause(self):
        text = event_agent_runner._prefix(
            event_type="screening_complete", entity_name=None, autonomy="act_tasks"
        )
        assert "about" not in text.split("Triggering event:")[1].split("\n")[0]
        assert "must not change carrier settings" not in text
        # The external-contact rule holds in both modes.
        assert "must not message a driver" in text


class TestStructuredOutcome:
    async def test_done_is_recorded_and_succeeds(self, db: AsyncSession):
        carrier = await _carrier(db)
        await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        run, deps = await _drive_llm_run(
            db, task, run, event, turn_done(input_tokens=3, output_tokens=4)
        )

        assert run.status is RunStatus.success
        assert run.output_text == REPORT
        assert run.output_data["outcome"] == "done"
        assert run.output_data["event_id"] == event.id
        assert (run.input_tokens, run.output_tokens) == (3, 4)
        assert deps.metadata["surface"] == "event_agent"

    async def test_needs_human_opens_an_owned_task_and_is_recorded(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.task import Task

        carrier = await _carrier(db)
        carrier.settings = {"assistant": {"agent_tasks_enabled": True}}
        await carrier.save(db)
        owner = await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        outcome = NeedsHuman(
            question="Which contact should hear about this?",
            why="Two are on file.",
            entity_type="driver",
            entity_id=1,
        )

        run, _deps = await _drive_llm_run(db, task, run, event, turn_done(outcome))

        assert run.status is RunStatus.success
        assert run.output_data["outcome"] == "needs_human"
        opened = await db.get(Task, run.output_data["task_id"])
        assert opened.assignee_ids == [owner.id]
        assert opened.ai_dedup_key == f"molly_ask:{task.id}:driver:1"
        assert "Which contact" in run.output_text

    async def test_failed_fails_the_run_with_the_tag_and_detail(self, db: AsyncSession):
        carrier = await _carrier(db)
        await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)

        run, _deps = await _drive_llm_run(
            db, task, run, event, turn_failed("model_error", "provider fell over")
        )

        assert run.status is RunStatus.failed
        assert "model_error: provider fell over" in run.error_message
        assert run.output_text is None


class TestBudgetStop:
    async def test_a_partial_report_is_a_delivered_success_flagged_as_such(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await _owner(db, carrier)
        _c, task, event, run = await _setup(db, config=_LLM_CONFIG, carrier=carrier)
        report = (
            "Stopped at budget: this run reached its usage limit before it "
            "finished, so what follows is partial."
        )

        run, _deps = await _drive_llm_run(
            db,
            task,
            run,
            event,
            turn_done(DoneOutcome(report=report), stopped_at_budget=True),
        )

        assert run.status is RunStatus.success
        assert run.output_text == report
        assert run.output_data["stopped_at_budget"] is True
        assert run.output_data["outcome"] == "done"
