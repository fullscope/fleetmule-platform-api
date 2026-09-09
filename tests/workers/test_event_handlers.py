"""What an event actually does, when it does not need a model.

These are the handlers that make the whole workstream visible: an event lands
and a task appears on somebody's list with the next action on it. They are
plain Python by design — no model call, no credit check — which is why the
shipped catalog is deterministic everywhere but one entry.

The property worth testing hardest is that a second run changes nothing. The
relay is at-least-once, so every one of these is called again after any
redelivery, and a handler that opened a second task each time would turn a
reliable pipe into a duplicate-work generator.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime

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
    ScheduledTask,
    ScheduledTaskType,
)
from fleetmule_core.models.task import Task
from sqlmodel import func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import event_handlers
from src.workers.tasks.event_handlers import (
    EVENT_HANDLERS,
    HandlerContext,
)
from src.workers.tasks.event_handlers import (
    _display_name as _display_name_of,
)

_seq = itertools.count(44_000_001)

#: Tasks are only created for carriers that opted in, so every fixture here
#: turns the gate on — otherwise these would all assert zero for the wrong
#: reason.
SETTINGS = {"assistant": {"agent_tasks_enabled": True, "event_agents_enabled": True}}


async def _carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(
        name="Handlers LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
        settings=SETTINGS,
    )
    await carrier.save(db)
    return carrier


async def _driver(db: AsyncSession, carrier: Carrier) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Dana",
        last_name="Candidate",
        email=f"dana{next(_seq)}@example.com",
    )
    await driver.save(db)
    return driver


async def _event(db: AsyncSession, carrier: Carrier, **kw) -> DomainEvent:
    event = DomainEvent(
        client_id=carrier.id,
        event_type=kw.pop("event_type", "hiring_step_blocked"),
        entity_type=kw.pop("entity_type", "driver"),
        entity_id=kw.pop("entity_id", None),
        source=kw.pop("source", "readiness"),
        **kw,
    )
    db.add(event)
    await db.flush()
    return event


async def _trigger(db: AsyncSession, carrier: Carrier) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name="T",
        task_type=ScheduledTaskType.event_agent,
        delivery_channels=[],
        next_run_at=None,
        config={},
        is_system=True,
    )
    await task.save(db)
    return task


async def _tasks(db: AsyncSession) -> int:
    return (await db.exec(select(func.count()).select_from(Task))).one()


async def _ctx(db: AsyncSession, carrier: Carrier, event: DomainEvent):
    return HandlerContext(
        event=event, task=await _trigger(db, carrier), carrier=carrier
    )


class TestTheRegistry:
    def test_every_handler_is_named_and_callable(self):
        """The registry is what ``fleetmule-core`` seeds against.

        A name here that is not callable would be seeded as a working
        subscription and fail on its first event.
        """
        assert EVENT_HANDLERS
        assert all(callable(fn) for fn in EVENT_HANDLERS.values())

    def test_it_matches_the_shipped_catalog_exactly(self):
        """Both directions.

        A catalog handler missing here is a subscription nothing can run; a
        handler here with no catalog entry is code nothing reaches.
        """
        from fleetmule_core.services.agent_trigger_catalog import CATALOG

        needed = {e.config.handler for e in CATALOG if e.config.handler}
        assert needed == set(EVENT_HANDLERS)


class TestHiringStepBlockedPost:
    async def test_it_opens_a_task_carrying_the_next_action(self, db: AsyncSession):
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)
        event = await _event(
            db,
            carrier,
            entity_id=driver.id,
            payload={"step_id": "mvr", "reason_code": "provider_overdue"},
        )

        result = await event_handlers.hiring_step_blocked_post(
            db, await _ctx(db, carrier, event)
        )

        assert result["created"] == 1
        task = (await db.exec(select(Task))).one()
        assert "MVR" in task.title
        # The reason codes carry their own next action, and every surface says
        # the same sentence about the same code.
        assert task.description
        assert task.linked_entity_id == driver.id

    async def test_running_it_twice_opens_one_task(self, db: AsyncSession):
        """The relay is at-least-once; this is the ordinary case."""
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)
        event = await _event(
            db,
            carrier,
            entity_id=driver.id,
            payload={"step_id": "mvr", "reason_code": "provider_overdue"},
        )
        ctx = await _ctx(db, carrier, event)

        first = await event_handlers.hiring_step_blocked_post(db, ctx)
        second = await event_handlers.hiring_step_blocked_post(db, ctx)

        assert first["created"] == 1
        assert second["created"] == 0
        assert await _tasks(db) == 1

    async def test_an_incomplete_payload_does_nothing_rather_than_guess(
        self, db: AsyncSession
    ):
        """The event's payload is what says which step and why.

        Without both there is no key to write and no sentence to put in the
        task — and inventing either would produce work nobody can action.
        """
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)
        event = await _event(db, carrier, entity_id=driver.id, payload={})

        result = await event_handlers.hiring_step_blocked_post(
            db, await _ctx(db, carrier, event)
        )

        assert result["created"] == 0
        assert result["skipped"] == "incomplete payload"
        assert await _tasks(db) == 0

    async def test_it_stamps_when_somebody_was_told(self, db: AsyncSession, admin_user):
        """``last_notified_at`` is written by whoever does the telling.

        The sync detects transitions and has no opinion about who hears, so if
        this did not stamp it nothing would. Needs a real recipient: the stamp
        follows the send, and a carrier with nobody on it is correctly left
        unstamped because nobody was told.
        """
        from tests.conftest import give_carrier_access

        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        driver = await _driver(db, carrier)
        state = CandidateStepState(
            client_id=carrier.id,
            driver_id=driver.id,
            step_id="mvr",
            status="blocked",
            blocked_reason_code="provider_overdue",
            fingerprint="f",
            since=datetime.now(UTC),
            last_evaluated_at=datetime.now(UTC),
        )
        db.add(state)
        await db.flush()
        event = await _event(
            db,
            carrier,
            entity_id=driver.id,
            payload={"step_id": "mvr", "reason_code": "provider_overdue"},
        )

        result = await event_handlers.hiring_step_blocked_post(
            db, await _ctx(db, carrier, event)
        )

        assert result["notified"] >= 1, "nobody was told, so nothing to stamp"
        await db.refresh(state)
        assert state.last_notified_at is not None

    async def test_a_carrier_with_nobody_on_it_is_left_unstamped(
        self, db: AsyncSession
    ):
        """The other side of the stamp.

        Stamping regardless would record that somebody was told when nobody
        was, and the stamp is what a later nudge reads to decide whether to
        speak up.
        """
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)
        state = CandidateStepState(
            client_id=carrier.id,
            driver_id=driver.id,
            step_id="mvr",
            status="blocked",
            blocked_reason_code="provider_overdue",
            fingerprint="f",
            since=datetime.now(UTC),
            last_evaluated_at=datetime.now(UTC),
        )
        db.add(state)
        await db.flush()
        event = await _event(
            db,
            carrier,
            entity_id=driver.id,
            payload={"step_id": "mvr", "reason_code": "provider_overdue"},
        )

        result = await event_handlers.hiring_step_blocked_post(
            db, await _ctx(db, carrier, event)
        )

        assert result["notified"] == 0
        await db.refresh(state)
        assert state.last_notified_at is None


class TestAnEventThatOutlivedItsSubject:
    async def test_a_deleted_candidate_is_not_an_error(self, db: AsyncSession):
        """An event outlives the row it points at.

        A driver removed between the emit and the dispatch means there is
        nothing to do — not that the handler failed, which would burn the
        run's retries and dead-letter a perfectly ordinary race.
        """
        carrier = await _carrier(db)
        event = await _event(db, carrier, entity_id=999_999, payload={})

        for name in ("hiring_step_blocked_post", "candidate_stall_task"):
            result = await EVENT_HANDLERS[name](db, await _ctx(db, carrier, event))
            assert result["skipped"] == "no candidate"

    async def test_another_carriers_driver_is_not_touched(self, db: AsyncSession):
        """The event carries an id, and ids are global.

        Without the carrier check a mis-addressed event would open a task for
        one carrier linked to another carrier's driver.
        """
        mine = await _carrier(db)
        theirs = await _carrier(db)
        stranger = await _driver(db, theirs)
        event = await _event(db, mine, entity_id=stranger.id, payload={})

        result = await event_handlers.candidate_stall_task(
            db, await _ctx(db, mine, event)
        )
        assert result["skipped"] == "no candidate"


class TestDocumentRenewalTask:
    async def test_it_opens_one_task_per_document(self, db: AsyncSession):
        carrier = await _carrier(db)
        event = await _event(
            db,
            carrier,
            event_type="document_expiring_soon",
            entity_type="document",
            entity_id=77,
            entity_name="Medical Card",
        )
        ctx = await _ctx(db, carrier, event)

        assert (await event_handlers.document_renewal_task(db, ctx))["created"] == 1
        assert (await event_handlers.document_renewal_task(db, ctx))["created"] == 0
        assert await _tasks(db) == 1

    async def test_an_event_about_something_else_is_ignored(self, db: AsyncSession):
        carrier = await _carrier(db)
        event = await _event(db, carrier, entity_type="driver", entity_id=1)
        result = await event_handlers.document_renewal_task(
            db, await _ctx(db, carrier, event)
        )
        assert result["created"] == 0


class TestCandidateStallTask:
    async def test_the_key_turns_over_weekly(self, db: AsyncSession):
        """A candidate stuck for a month should be raised more than once, and
        less than daily."""
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)

        first = await _event(
            db,
            carrier,
            event_type="candidate_stalled",
            entity_id=driver.id,
            payload={"step_id": "mvr", "days_blocked": 4},
            occurred_at=datetime(2026, 1, 5, tzinfo=UTC),
        )
        later = await _event(
            db,
            carrier,
            event_type="candidate_stalled",
            entity_id=driver.id,
            payload={"step_id": "mvr", "days_blocked": 11},
            occurred_at=datetime(2026, 1, 13, tzinfo=UTC),
        )

        a = await event_handlers.candidate_stall_task(
            db, await _ctx(db, carrier, first)
        )
        b = await event_handlers.candidate_stall_task(
            db, await _ctx(db, carrier, later)
        )
        assert a["created"] == 1
        assert b["created"] == 1
        assert await _tasks(db) == 2

    async def test_it_opens_work_rather_than_messaging_the_driver(
        self, db: AsyncSession
    ):
        """Reaching out to a driver on the platform's own initiative is a
        decision with an approval in front of it, and that approval does not
        exist yet."""
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)
        event = await _event(
            db,
            carrier,
            event_type="candidate_stalled",
            entity_id=driver.id,
            payload={"step_id": "mvr", "days_blocked": 5},
        )

        await event_handlers.candidate_stall_task(db, await _ctx(db, carrier, event))
        task = (await db.exec(select(Task))).one()
        assert "Reach out" in task.title


class TestOrderFailedTask:
    """A screening order that will not go through.

    The dedup key is the whole behaviour here. It named the *event* at first,
    which meant every retry of a failing order opened another identical task —
    the "reminder #19" shape this workstream exists to avoid.
    """

    async def _fire(self, db: AsyncSession, carrier, driver, **payload) -> dict:
        event = await _event(
            db,
            carrier,
            event_type="mvr_completed",
            entity_type="driver",
            entity_id=driver.id,
            source="notify",
            payload={"passed": False, "screening_type": "mvr", **payload},
        )
        return await event_handlers.order_failed_task(
            db, await _ctx(db, carrier, event)
        )

    async def test_it_opens_a_task_naming_the_screening(self, db: AsyncSession):
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)

        assert (await self._fire(db, carrier, driver))["created"] == 1

        task = (await db.exec(select(Task))).one()
        assert "MVR" in task.title
        assert _display_name_of(driver) in task.title

    async def test_the_same_failure_again_opens_no_second_task(self, db: AsyncSession):
        """Two attempts at the same order, failing the same way, are one
        problem — and it is still unsolved, not twice as bad."""
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)

        assert (await self._fire(db, carrier, driver, reason_code="invalid_license"))[
            "created"
        ] == 1
        assert (await self._fire(db, carrier, driver, reason_code="invalid_license"))[
            "created"
        ] == 0
        assert await _tasks(db) == 1

    async def test_a_different_reason_is_different_work(self, db: AsyncSession):
        """A bad licence number and a dead provider are two things to go and
        do, which is the argument ``blocked_key`` already makes."""
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)

        await self._fire(db, carrier, driver, reason_code="invalid_license")
        assert (await self._fire(db, carrier, driver, reason_code="provider_error"))[
            "created"
        ] == 1
        assert await _tasks(db) == 2

    async def test_two_reasonless_failures_collapse_rather_than_pile_up(
        self, db: AsyncSession
    ):
        """ "We don't know why" twice is one piece of work.

        The collapse is decided in the key helper rather than left to an empty
        segment, so it says so instead of merging with whatever else happens to
        be absent.
        """
        carrier = await _carrier(db)
        driver = await _driver(db, carrier)

        assert (await self._fire(db, carrier, driver))["created"] == 1
        assert (await self._fire(db, carrier, driver))["created"] == 0
        assert await _tasks(db) == 1
