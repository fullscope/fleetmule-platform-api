"""Matching a domain event to the triggers that asked for it.

Five gates, and the tests that matter are the ones about *not* dispatching. A
relay that fired every trigger on every event would still look correct on the
happy path and would wake an agent for every notification the platform sends.

The last gate is the only one that is a guarantee rather than an optimisation:
the run row's unique index. The relay is at-least-once by construction, so the
same event reaches the same trigger again after any redelivery, and everything
above the index only makes that cheaper to refuse.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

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

from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    TriggeredBy,
)
from fleetmule_core.schemas.event_trigger import EventTriggerConfig
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.event_trigger_dispatch import dispatch_event

_usdot = itertools.count(55_000_001)

#: Settings with the carrier's outward-effect gate open. The gated triggers are
#: off by default, so most of these tests would dispatch nothing without it.
GATE_ON = {"assistant": {"event_agents_enabled": True}}


async def _carrier(db: AsyncSession, *, settings: dict | None = None) -> Carrier:
    carrier = Carrier(
        name="Dispatch LLC",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
        settings=settings,
    )
    await carrier.save(db)
    return carrier


async def _trigger(db: AsyncSession, carrier: Carrier, **overrides) -> ScheduledTask:
    config = EventTriggerConfig(
        event_types=overrides.pop("event_types", ["mvr_completed"]),
        handler=overrides.pop("handler", "readiness_recompute"),
        catalog_key=overrides.pop("catalog_key", None),
        **overrides,
    )
    task = ScheduledTask(
        client_id=carrier.id,
        name="Trigger",
        task_type=ScheduledTaskType.event_agent,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=None,
        config=config.model_dump(mode="json"),
        is_system=True,
    )
    await task.save(db)
    return task


async def _event(db: AsyncSession, carrier: Carrier, **overrides) -> DomainEvent:
    event = DomainEvent(
        client_id=carrier.id,
        event_type=overrides.pop("event_type", "mvr_completed"),
        entity_type=overrides.pop("entity_type", "driver"),
        entity_id=overrides.pop("entity_id", 42),
        source=overrides.pop("source", "notify"),
        **overrides,
    )
    db.add(event)
    await db.flush()
    return event


def _redis() -> AsyncMock:
    """A Redis that always grants the cooldown."""
    client = AsyncMock()
    client.set.return_value = True
    return client


class TestMatching:
    async def test_a_matching_event_creates_a_run(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier)
        event = await _event(db, carrier)

        dispatches = await dispatch_event(
            db, event, redis=_redis(), carrier_settings=carrier.settings
        )

        assert [d.task_id for d in dispatches] == [task.id]
        run = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.scheduled_task_id == task.id
                )
            )
        ).one()
        assert run.triggered_by == TriggeredBy.event
        assert run.trigger_event_id == event.id

    async def test_an_unmatched_event_type_dispatches_nothing(self, db: AsyncSession):
        carrier = await _carrier(db)
        await _trigger(db, carrier, event_types=["psp_completed"])
        event = await _event(db, carrier, event_type="mvr_completed")

        assert (
            await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

    async def test_an_entity_type_the_trigger_did_not_ask_for_is_skipped(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await _trigger(db, carrier, entity_types=["vehicle"])
        event = await _event(db, carrier, entity_type="driver")

        assert (
            await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

    async def test_conditions_are_match_all_against_the_payload(self, db: AsyncSession):
        """The same semantics as a UnifiedChat automation rule.

        Deliberately the same: a carrier who has learned one of these should
        not have to learn two.
        """
        carrier = await _carrier(db)
        await _trigger(db, carrier, conditions={"failed": True})

        misses = await _event(db, carrier, payload={"failed": False})
        assert (
            await dispatch_event(
                db, misses, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

        hits = await _event(db, carrier, payload={"failed": True, "extra": 1})
        assert (
            len(
                await dispatch_event(
                    db, hits, redis=_redis(), carrier_settings=carrier.settings
                )
            )
            == 1
        )

    async def test_a_paused_trigger_is_not_woken(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier)
        task.status = ScheduledTaskStatus.paused
        await task.save(db)
        event = await _event(db, carrier)

        assert (
            await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

    async def test_another_carriers_trigger_is_never_woken(self, db: AsyncSession):
        """Tenant scoping, on the path where an event fans out to subscribers.

        A trigger matched across carriers would run one carrier's automation
        against another's driver.
        """
        mine = await _carrier(db)
        theirs = await _carrier(db)
        await _trigger(db, theirs)
        event = await _event(db, mine)

        assert (
            await dispatch_event(
                db, event, redis=_redis(), carrier_settings=mine.settings
            )
            == []
        )


class TestTheCarriersGate:
    async def test_a_gated_trigger_is_silent_until_the_carrier_opts_in(
        self, db: AsyncSession
    ):
        """The gated ones produce something a person sees.

        Off by default because the first pass over a carrier that has never had
        it crosses every candidate already blocked, and announcing a standing
        backlog as though it just happened is how a useful signal teaches
        people to ignore it.
        """
        carrier = await _carrier(db)
        await _trigger(
            db,
            carrier,
            event_types=["hiring_step_blocked"],
            handler="hiring_step_blocked_post",
            catalog_key="hiring_step_blocked_post",
        )
        event = await _event(db, carrier, event_type="hiring_step_blocked")

        assert (
            await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

        assert (
            len(
                await dispatch_event(
                    db, event, redis=_redis(), carrier_settings=GATE_ON
                )
            )
            == 1
        )

    async def test_readiness_recompute_runs_with_the_gate_shut(self, db: AsyncSession):
        """The exempt side, and the reason the exemption exists.

        It writes derived state and nothing a person sees. Gating it would mean
        a carrier turning the feature on later sees a fortnight of transitions
        at once instead of today's.
        """
        carrier = await _carrier(db)
        await _trigger(db, carrier, catalog_key="readiness_recompute")
        event = await _event(db, carrier)

        assert (
            len(
                await dispatch_event(
                    db, event, redis=_redis(), carrier_settings=carrier.settings
                )
            )
            == 1
        )


class TestMollyPaused:
    """While the autonomy policy holds Molly paused, no event wakes her.

    Skipped here rather than only refused by the runner, because a run the
    runner then closed would already count against the trigger's daily cap. The
    deterministic handlers are not her autonomous work, so they keep going.
    """

    _CHECK = "src.services.event_trigger_dispatch.paused_policy"

    async def test_a_trigger_that_wakes_her_creates_no_run_and_a_handler_still_does(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await _trigger(db, carrier, mode="llm", handler=None)
        handler = await _trigger(db, carrier)
        event = await _event(db, carrier)

        with patch(self._CHECK, new_callable=AsyncMock, return_value=MagicMock()):
            dispatches = await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )

        assert [d.task_id for d in dispatches] == [handler.id]
        runs_for = (await db.exec(select(ScheduledTaskRun.scheduled_task_id))).all()
        assert set(runs_for) == {handler.id}

    async def test_a_skipped_event_does_not_spend_the_daily_cap(self, db: AsyncSession):
        """The reason this gate sits here, and not only in the runner."""
        carrier = await _carrier(db)
        await _trigger(db, carrier, mode="llm", handler=None, max_runs_per_day=1)

        while_paused = await _event(db, carrier, entity_id=1)
        with patch(self._CHECK, new_callable=AsyncMock, return_value=MagicMock()):
            assert (
                await dispatch_event(
                    db, while_paused, redis=_redis(), carrier_settings=carrier.settings
                )
                == []
            )

        once_resumed = await _event(db, carrier, entity_id=2)
        with patch(self._CHECK, new_callable=AsyncMock, return_value=None):
            dispatches = await dispatch_event(
                db, once_resumed, redis=_redis(), carrier_settings=carrier.settings
            )
        assert len(dispatches) == 1

    async def test_she_is_asked_once_per_event_however_many_triggers_would_wake_her(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        for _ in range(2):
            await _trigger(db, carrier, mode="llm", handler=None)
        event = await _event(db, carrier)

        with patch(self._CHECK, new_callable=AsyncMock, return_value=None) as asked:
            dispatches = await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )

        assert len(dispatches) == 2
        asked.assert_awaited_once_with(db, carrier.id)

    async def test_nothing_that_would_not_wake_her_asks(self, db: AsyncSession):
        """A handler never asks, nor does a trigger the carrier's gate refused."""
        carrier = await _carrier(db)
        await _trigger(db, carrier)
        await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            catalog_key="screening_verdict_summary",
        )
        event = await _event(db, carrier)

        with patch(self._CHECK, new_callable=AsyncMock) as asked:
            dispatches = await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )

        assert len(dispatches) == 1
        asked.assert_not_awaited()

    async def test_a_check_that_fails_dispatches_and_leaves_the_runner_to_refuse(
        self, db: AsyncSession
    ):
        """Failing open, because the runner asks again before it starts anything.

        Failing closed would drop this event for the trigger for good. The
        savepoint that keeps the failure from aborting the relay's transaction
        on PostgreSQL is not something SQLite can show: it stays usable after a
        failed statement either way.
        """
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, mode="llm", handler=None)
        event = await _event(db, carrier)

        with patch(
            self._CHECK,
            new_callable=AsyncMock,
            side_effect=RuntimeError("policy lookup failed"),
        ):
            dispatches = await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )

        assert [d.task_id for d in dispatches] == [task.id]

    async def test_what_a_failed_check_wrote_goes_with_it(self, db: AsyncSession):
        """The savepoint, pinned the one way SQLite can show it: a check that
        writes and then fails takes its write with it, rather than leaving it in
        the relay's transaction to commit with the batch."""
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, mode="llm", handler=None)
        event = await _event(db, carrier)

        async def _writes_then_fails(session: AsyncSession, _carrier_id: int):
            session.add(
                Carrier(
                    name="Left behind",
                    usdot_number=str(next(_usdot)),
                    driver_count=0,
                    vehicle_count=0,
                )
            )
            await session.flush()
            raise RuntimeError("policy lookup failed")

        with patch(self._CHECK, new_callable=AsyncMock, side_effect=_writes_then_fails):
            dispatches = await dispatch_event(
                db, event, redis=_redis(), carrier_settings=carrier.settings
            )

        assert [d.task_id for d in dispatches] == [task.id]
        left = await db.exec(select(Carrier).where(Carrier.name == "Left behind"))
        assert left.all() == []


class TestTheDailyCap:
    async def test_the_cap_refuses_the_event_after_it(self, db: AsyncSession):
        """Distinct events, so nothing else could be refusing the second."""
        carrier = await _carrier(db)
        await _trigger(db, carrier, max_runs_per_day=1, mode="llm", handler=None)

        first = await _event(db, carrier, entity_id=1)
        assert (
            len(
                await dispatch_event(
                    db, first, redis=_redis(), carrier_settings=carrier.settings
                )
            )
            == 1
        )

        second = await _event(db, carrier, entity_id=2)
        assert (
            await dispatch_event(
                db, second, redis=_redis(), carrier_settings=carrier.settings
            )
            == []
        )

    async def test_a_redelivery_does_not_spend_the_carriers_budget(
        self, db: AsyncSession
    ):
        """The cap counts run rows, and that is what makes this true.

        The relay is at-least-once, so the same event arrives again after any
        broker hiccup. Charging for it would make a carrier's daily allowance a
        function of how often the infrastructure stuttered — and the second
        arrival is the same occurrence, which the run's unique index refuses
        without creating a row.

        ``redis=None`` so the cooldown cannot be what refuses anything here;
        this is about the cap and the index.
        """
        carrier = await _carrier(db)
        await _trigger(db, carrier, max_runs_per_day=2, mode="llm", handler=None)

        first = await _event(db, carrier, entity_id=1)
        assert (
            len(
                await dispatch_event(
                    db, first, redis=None, carrier_settings=carrier.settings
                )
            )
            == 1
        )

        # The same event again — a redelivery, not a new occurrence.
        assert (
            await dispatch_event(
                db, first, redis=None, carrier_settings=carrier.settings
            )
            == []
        )

        # The budget is untouched, so a genuinely new event still gets through.
        second = await _event(db, carrier, entity_id=2)
        assert (
            len(
                await dispatch_event(
                    db, second, redis=None, carrier_settings=carrier.settings
                )
            )
            == 1
        )

    async def test_yesterdays_runs_do_not_count_against_today(self, db: AsyncSession):
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, max_runs_per_day=1, mode="llm", handler=None)
        stale = ScheduledTaskRun(
            scheduled_task_id=task.id,
            client_id=carrier.id,
            triggered_by=TriggeredBy.event,
        )
        stale.created_at = datetime.now(UTC) - timedelta(days=2)
        db.add(stale)
        await db.flush()

        event = await _event(db, carrier)
        assert (
            len(
                await dispatch_event(
                    db, event, redis=_redis(), carrier_settings=carrier.settings
                )
            )
            == 1
        )


class TestTheCooldown:
    async def test_a_held_cooldown_skips_the_trigger(self, db: AsyncSession):
        carrier = await _carrier(db)
        await _trigger(db, carrier, cooldown_seconds=600)
        event = await _event(db, carrier)

        redis = AsyncMock()
        redis.set.return_value = None  # somebody already holds it

        assert (
            await dispatch_event(
                db, event, redis=redis, carrier_settings=carrier.settings
            )
            == []
        )

    async def test_it_is_keyed_on_the_entity_not_the_event(self, db: AsyncSession):
        """Five documents expiring on one driver on one morning is one thing to
        tell somebody about."""
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, cooldown_seconds=600)
        event = await _event(db, carrier, entity_id=7)
        redis = _redis()

        await dispatch_event(db, event, redis=redis, carrier_settings=carrier.settings)
        key = redis.set.call_args.args[0]
        assert key == f"event_agent:{task.id}:driver:7"

    async def test_no_redis_dispatches_rather_than_refuses(self, db: AsyncSession):
        """Losing the cache costs coalescing, not correctness.

        Failing closed would make a Redis outage look like the platform
        quietly stopping — and the run's unique index is the actual guarantee.
        """
        carrier = await _carrier(db)
        await _trigger(db, carrier, cooldown_seconds=600)
        event = await _event(db, carrier)

        assert (
            len(
                await dispatch_event(
                    db, event, redis=None, carrier_settings=carrier.settings
                )
            )
            == 1
        )

    async def test_a_broken_redis_does_not_stop_the_platform_noticing(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        await _trigger(db, carrier, cooldown_seconds=600)
        event = await _event(db, carrier)

        redis = AsyncMock()
        redis.set.side_effect = RuntimeError("connection reset")

        assert (
            len(
                await dispatch_event(
                    db, event, redis=redis, carrier_settings=carrier.settings
                )
            )
            == 1
        )


class TestIdempotency:
    async def test_the_same_event_twice_creates_one_run(self, db: AsyncSession):
        """The guarantee, as opposed to the three optimisations above it.

        The relay is at-least-once by construction, so this is the ordinary
        case rather than the exotic one.
        """
        carrier = await _carrier(db)
        task = await _trigger(db, carrier, cooldown_seconds=0)
        event = await _event(db, carrier)

        first = await dispatch_event(
            db, event, redis=_redis(), carrier_settings=carrier.settings
        )
        second = await dispatch_event(
            db, event, redis=_redis(), carrier_settings=carrier.settings
        )

        assert len(first) == 1
        assert second == []
        runs = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.scheduled_task_id == task.id
                )
            )
        ).all()
        assert len(runs) == 1

    async def test_two_triggers_both_take_the_same_event(self, db: AsyncSession):
        """The index is per ``(trigger, event)``, not per event.

        Two subscriptions to one occurrence is the ordinary shape — recompute
        readiness *and* summarise the result — and a per-event constraint would
        silently let whichever ran first suppress the other.
        """
        carrier = await _carrier(db)
        await _trigger(db, carrier, cooldown_seconds=0)
        await _trigger(db, carrier, handler="order_failed_task", cooldown_seconds=0)
        event = await _event(db, carrier)

        assert (
            len(
                await dispatch_event(
                    db, event, redis=_redis(), carrier_settings=carrier.settings
                )
            )
            == 2
        )


class TestBadConfiguration:
    async def test_a_config_the_dispatcher_cannot_read_is_skipped_not_fatal(
        self, db: AsyncSession
    ):
        """One hand-edited row must not stop the other triggers on the event.

        Skipped loudly rather than silently: the symptom otherwise is "my
        trigger stopped firing" with nothing to go on.
        """
        carrier = await _carrier(db)
        broken = await _trigger(db, carrier)
        broken.config = {"event_types": []}  # refused by the schema
        await broken.save(db)
        good = await _trigger(db, carrier, cooldown_seconds=0)
        event = await _event(db, carrier)

        dispatches = await dispatch_event(
            db, event, redis=_redis(), carrier_settings=carrier.settings
        )
        assert [d.task_id for d in dispatches] == [good.id]


class TestWhichRunnerTheDispatchNames:
    """A dispatch says which runner takes it, and on what delay.

    The two are not interchangeable: one costs a model call against the
    carrier's monthly allowance and sits on the agent queue, the other is plain
    Python on the default queue. ``mode`` is the only thing that decides, and
    the relay reads it without a second opinion — so if this were wrong the
    deterministic handlers would be charged for, or the orchestrator would be
    woken on the queue that must not block.
    """

    async def test_a_deterministic_trigger_is_dispatched_with_no_delay(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, settings=GATE_ON)
        await _trigger(db, carrier)
        event = await _event(db, carrier)

        dispatches = await dispatch_event(
            db, event, redis=None, carrier_settings=carrier.settings
        )

        assert len(dispatches) == 1
        assert dispatches[0].mode == "deterministic"
        assert dispatches[0].handler == "readiness_recompute"
        # A handler that opens a task should not wait out an agent's window.
        assert dispatches[0].countdown == 0

    async def test_an_llm_trigger_carries_its_coalescing_delay(self, db: AsyncSession):
        """The delay is the point of the LLM path.

        A burst of events about one candidate should be read by one run that
        can see all of them, rather than three each seeing a third.
        """
        carrier = await _carrier(db, settings=GATE_ON)
        await _trigger(
            db,
            carrier,
            mode="llm",
            handler=None,
            coalesce_seconds=120,
        )
        event = await _event(db, carrier)

        dispatches = await dispatch_event(
            db, event, redis=None, carrier_settings=carrier.settings
        )

        assert len(dispatches) == 1
        assert dispatches[0].mode == "llm"
        assert dispatches[0].handler is None
        assert dispatches[0].countdown == 120

    async def test_the_run_records_which_event_woke_it(self, db: AsyncSession):
        """``trigger_event_id`` is the audit chain the whole workstream rests
        on: occurrence → run → whatever the run wrote."""
        carrier = await _carrier(db, settings=GATE_ON)
        task = await _trigger(db, carrier)
        event = await _event(db, carrier)

        dispatches = await dispatch_event(
            db, event, redis=None, carrier_settings=carrier.settings
        )

        run = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.id == dispatches[0].run_id
                )
            )
        ).one()
        assert run.trigger_event_id == event.id
        assert run.scheduled_task_id == task.id
        assert run.triggered_by == TriggeredBy.event


class TestTheSourceGate:
    """One event type, two producers, and which of them a trigger meant.

    ``KNOWN_EVENT_TYPES`` carries the legacy ``NotificationType`` names, so an
    occurrence and the notification *about* that occurrence can share a name.
    A handler that reacts by telling somebody therefore mints the very event it
    subscribes to — with the fan-out's payload, which carries none of what it
    needs — and wakes itself for a run that can only skip.
    """

    async def test_a_trigger_scoped_to_a_source_ignores_the_others(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, settings=GATE_ON)
        await _trigger(db, carrier, sources=["readiness"])

        wanted = await _event(db, carrier, source="readiness")
        unwanted = await _event(db, carrier, source="notify")

        assert await dispatch_event(
            db, wanted, redis=None, carrier_settings=carrier.settings
        )
        assert (
            await dispatch_event(
                db, unwanted, redis=None, carrier_settings=carrier.settings
            )
            == []
        )

    async def test_an_unscoped_trigger_still_takes_any_source(self, db: AsyncSession):
        """Empty means "any" — most event types have a single producer, and
        making every trigger name one would be ceremony."""
        carrier = await _carrier(db, settings=GATE_ON)
        await _trigger(db, carrier)

        for source in ("readiness", "notify", "service"):
            event = await _event(db, carrier, source=source)
            assert await dispatch_event(
                db, event, redis=None, carrier_settings=carrier.settings
            ), source
