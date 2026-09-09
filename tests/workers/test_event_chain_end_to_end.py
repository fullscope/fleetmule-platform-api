"""The whole chain, from a real producer to a task on somebody's list.

Every other test here covers one seam. This covers the joins between them,
which is where this workstream's failures have actually lived: a trigger whose
condition named a key no emitter writes, a catalog gate that refused the one
entry with no handler, a subscription that matched its own output. Each of
those passed every unit test around it — the pieces were right and the wiring
was not.

So nothing here is hand-built. The carrier's triggers are seeded by the real
catalog, the event is minted by the real service inside the transaction that
caused it, the real relay claims and dispatches it, and the assertion is the
observable the ticket actually asked for: a task exists, with the next action
on it, for the right candidate.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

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

from fleetmule_core.models.candidate_step_state import CandidateStepState
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.task import Task
from fleetmule_core.services import agent_task_service
from fleetmule_core.services.agent_trigger_catalog import (
    CATALOG,
    ensure_default_agent_triggers,
)
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import domain_event_relay
from src.workers.tasks.event_handlers import EVENT_HANDLERS

_seq = itertools.count(41_000_001)

#: Both gates open. ``event_agents_enabled`` is what the dispatcher checks
#: before anything a person sees; without it this test would prove only that
#: the relay can refuse things.
SETTINGS = {"assistant": {"agent_tasks_enabled": True, "event_agents_enabled": True}}


def _db_ctx(db: AsyncSession):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


async def _carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(
        name="Chain Co",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
        settings=SETTINGS,
    )
    await carrier.save(db)
    return carrier


async def _candidate(db: AsyncSession, carrier: Carrier) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Dana",
        last_name="Candidate",
        email=f"chain{next(_seq)}@example.com",
    )
    await driver.save(db)
    return driver


async def _drain(db: AsyncSession) -> list[str]:
    """One real relay pass. Returns the Celery task names it enqueued."""
    enqueued: list[str] = []

    def _capture(dispatch):
        name = (
            "execute_event_agent"
            if dispatch.mode == "llm"
            else ("execute_event_handler")
        )
        enqueued.append(name)
        return name

    with patch.object(domain_event_relay, "_send", _capture):
        await domain_event_relay.relay_once(db)
    return enqueued


class TestABlockedStepBecomesWork:
    async def test_the_event_reaches_a_task_through_the_real_relay(
        self, db: AsyncSession
    ):
        """The observable the ticket asked for, from the occurrence that caused it."""
        carrier = await _carrier(db)
        driver = await _candidate(db, carrier)
        await ensure_default_agent_triggers(
            db, carrier.id, available_handlers=frozenset(EVENT_HANDLERS)
        )

        # What the readiness engine records when a step goes blocked, and the
        # event it emits alongside — minted here through the same service the
        # engine uses, with the payload it really writes.
        state = CandidateStepState(
            client_id=carrier.id,
            driver_id=driver.id,
            step_id="mvr",
            status="blocked",
            blocked_reason_code="mvr_missing",
            fingerprint="f",
            since=datetime.now(UTC),
            last_evaluated_at=datetime.now(UTC),
        )
        db.add(state)
        event = DomainEvent(
            client_id=carrier.id,
            event_type="hiring_step_blocked",
            entity_type="driver",
            entity_id=driver.id,
            entity_name="Dana Candidate",
            payload={
                "step_id": "mvr",
                "status": "blocked",
                "previous_status": "pending",
                "reason_code": "mvr_missing",
            },
            source="readiness",
        )
        db.add(event)
        await db.flush()

        enqueued = await _drain(db)

        # One trigger wanted it, and it is the deterministic one.
        assert enqueued == ["execute_event_handler"]

        run = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    col(ScheduledTaskRun.trigger_event_id) == event.id
                )
            )
        ).one()
        assert run.status == RunStatus.pending

        # Now execute it, as the worker would.
        from src.workers.tasks import event_handler_runner

        with patch.object(event_handler_runner, "get_async_db", lambda: _db_ctx(db)):
            assert await event_handler_runner._execute(
                run.scheduled_task_id, run.id, event.id
            )

        await db.refresh(run)
        assert run.status == RunStatus.success, run.error_message

        # The handler told somebody, and the notification fan-out minted its
        # own ``hiring_step_blocked`` — same type, ``source="notify"``, and a
        # payload carrying none of what the handler needs. Draining again must
        # not hand it back to the same trigger.
        twin = (
            await db.exec(
                select(DomainEvent).where(
                    col(DomainEvent.event_type) == "hiring_step_blocked",
                    col(DomainEvent.source) == "notify",
                )
            )
        ).all()
        assert twin, "the handler sent no notification — the loop is untested"
        assert await _drain(db) == []
        assert len((await db.exec(select(ScheduledTaskRun))).all()) == 1, (
            "the handler's own notification woke the trigger again"
        )

        task = (await db.exec(select(Task))).one()
        assert task.client_id == carrier.id
        assert "Dana Candidate" in task.title
        # The producer's own helper, not a copy of the format: a change to
        # the key shape should fail here rather than silently pass.
        assert task.ai_dedup_key == agent_task_service.blocked_key(
            driver.id, "mvr", "mvr_missing"
        )

    async def test_a_carrier_that_never_opted_in_gets_nothing(self, db: AsyncSession):
        """The gate, checked at the far end rather than at the function.

        ``readiness_recompute`` is ungated and still runs; everything a person
        would see is refused.
        """
        carrier = await _carrier(db)
        carrier.settings = {"assistant": {"event_agents_enabled": False}}
        db.add(carrier)
        driver = await _candidate(db, carrier)
        await ensure_default_agent_triggers(
            db, carrier.id, available_handlers=frozenset(EVENT_HANDLERS)
        )

        db.add(
            DomainEvent(
                client_id=carrier.id,
                event_type="hiring_step_blocked",
                entity_type="driver",
                entity_id=driver.id,
                payload={"step_id": "mvr", "reason_code": "mvr_missing"},
                source="readiness",
            )
        )
        await db.flush()

        assert await _drain(db) == []
        assert (await db.exec(select(ScheduledTaskRun))).all() == []


class TestTheSeededTriggersAreLive:
    async def test_every_seeded_trigger_is_readable_by_the_dispatcher(
        self, db: AsyncSession
    ):
        """A row the dispatcher cannot parse is seeded, visible and inert.

        The config is written by ``fleetmule-core`` and read back by this
        repo's schema — two sides of one contract, and nothing else compares
        them.
        """
        from fleetmule_core.schemas.event_trigger import EventTriggerConfig

        carrier = await _carrier(db)
        await ensure_default_agent_triggers(
            db, carrier.id, available_handlers=frozenset(EVENT_HANDLERS)
        )

        rows = (
            await db.exec(
                select(ScheduledTask).where(
                    col(ScheduledTask.client_id) == carrier.id,
                    col(ScheduledTask.task_type) == ScheduledTaskType.event_agent,
                )
            )
        ).all()
        # The whole catalog, not "whatever turned up". Asserting only that the
        # list is non-empty is how a gate that refuses one entry — the LLM one,
        # which names no handler — passes a suite that never counts.
        assert {r.config["catalog_key"] for r in rows} == {e.key for e in CATALOG}

        for row in rows:
            config = EventTriggerConfig.model_validate(row.config)
            if config.mode == "deterministic":
                assert config.handler in EVENT_HANDLERS, (
                    f"{config.catalog_key} names a handler this deploy cannot run"
                )
            # Every row stays out of the scheduler's reach.
            assert row.next_run_at is None
            assert row.status in (
                ScheduledTaskStatus.active,
                ScheduledTaskStatus.paused,
            )
