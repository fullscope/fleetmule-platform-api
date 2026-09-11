"""The domain-event outbox relay.

``fleetmule-core`` writes a ``domain_events`` row inside the transaction that
made something happen; this is what carries it onward. What is under test here
is the machinery around the dispatch rather than any particular subscriber —
the trigger catalog has its own tests — so that a pending row is claimed exactly
once, that a row the relay is finished with leaves the pending set by one door
or another, and that a failure is counted, explained and retried rather than
lost or spun on.

The last of those is the one that matters most and is easiest to get wrong. The
usual reason a dispatch fails is that the broker is unreachable, which fails
every event in the batch identically — so a relay that retried on every 15s
tick would burn its whole attempt budget inside a minute-long blip and
dead-letter the entire outbox.

One guarantee is deliberately *not* proved here. ``FOR UPDATE SKIP LOCKED`` is
a silent no-op on SQLite — it parses, and the single database-level writer lock
serialises everything regardless — so "two concurrent passes take disjoint
rows" is only meaningful against PostgreSQL. What is portable, and covered, is
the claim-once semantics either way: two sequential passes never hand the same
event to the dispatcher twice.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import itertools
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from celery.exceptions import SoftTimeLimitExceeded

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

from fleetmule_core.models.carrier import Carrier as Client
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import domain_event_relay

# ``domain_events`` is not in any released fleetmule-core yet, and the relay is
# written to survive that window — it catches the ``ModuleNotFoundError`` and
# no-ops. A bare import here does not skip in that window: it is a collection
# error, and pytest aborts the *whole run* on one, so the file written to prove
# the graceful path is what makes the suite unrunnable for everybody until the
# pin moves.
DomainEvent = pytest.importorskip(
    "fleetmule_core.models.domain_event",
    reason="fleetmule-core does not carry domain_events at the pinned tag",
).DomainEvent

_usdot = itertools.count(90_000_001)


async def _carrier(db: AsyncSession, *, name: str, deleted: bool = False) -> Client:
    carrier = Client(
        name=name,
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    if deleted:
        carrier.deleted_at = datetime.now(UTC)
    await carrier.save(db)
    return carrier


async def _event(db: AsyncSession, carrier: Client, **overrides) -> DomainEvent:
    event = DomainEvent(
        client_id=carrier.id,
        event_type=overrides.pop("event_type", "mvr_completed"),
        source="notify",
        **overrides,
    )
    db.add(event)
    await db.flush()
    return event


def _db_ctx(db: AsyncSession):
    """The worker's session factory, standing in for the real one."""

    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


async def _reload(db: AsyncSession, event: DomainEvent) -> DomainEvent:
    await db.refresh(event)
    return event


async def _pending_ids(db: AsyncSession) -> list[int]:
    rows = (
        await db.exec(
            select(DomainEvent.id)
            .where(
                DomainEvent.published_at.is_(None),
                DomainEvent.failed_at.is_(None),
            )
            .order_by(DomainEvent.id)
        )
    ).all()
    return list(rows)


class TestPublishing:
    async def test_a_pending_event_is_published(self, db: AsyncSession):
        """Deliberately does not patch the seam.

        Every other test here stubs ``dispatch_domain_event`` out, and the
        relay wraps it in a broad ``except Exception`` — so a call site and a
        signature that disagreed would surface as "the event failed to
        dispatch", not as the TypeError it is. This is the one test that would
        notice, which is why it drives the real function.
        """
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        assert await domain_event_relay.relay_once(db) == 1

        await _reload(db, event)
        assert event.published_at is not None
        assert event.failed_at is None
        assert event.attempts == 0
        assert event.last_error is None

    async def test_a_published_event_is_never_claimed_again(self, db: AsyncSession):
        """Two passes, one dispatch. At-least-once is the guarantee; the relay
        should not be casually turning it into every-15-seconds."""
        carrier = await _carrier(db, name="Relay Carrier")
        await _event(db, carrier)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            return_value=[],
        ) as dispatch:
            assert await domain_event_relay.relay_once(db) == 1
            assert await domain_event_relay.relay_once(db) == 0

        assert dispatch.call_count == 1

    async def test_every_claimed_event_reaches_the_dispatch_seam(
        self, db: AsyncSession
    ):
        """The seam the trigger catalog plugs into.

        Called once per claimed event, with the event itself and in id order: a
        relay that published rows without offering them to subscribers would
        look identical from every other angle here.
        """
        carrier = await _carrier(db, name="Relay Carrier")
        first = await _event(db, carrier, event_type="mvr_completed")
        second = await _event(db, carrier, event_type="psp_completed")

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            return_value=[],
        ) as dispatch:
            await domain_event_relay.relay_once(db)

        assert [call.args[1].id for call in dispatch.call_args_list] == [
            first.id,
            second.id,
        ]

    async def test_an_empty_outbox_is_a_no_op(self, db: AsyncSession):
        assert await domain_event_relay.relay_once(db) == 0

    async def test_a_batch_is_capped_and_taken_in_id_order(self, db: AsyncSession):
        """Oldest first, so a backlog drains in the order it happened rather
        than starving whatever sits at the end of it."""
        carrier = await _carrier(db, name="Relay Carrier")
        events = [await _event(db, carrier) for _ in range(5)]

        with patch.object(domain_event_relay, "BATCH_SIZE", 2):
            assert await domain_event_relay.relay_once(db) == 2

        assert await _pending_ids(db) == [e.id for e in events[2:]]


class TestSoftDeletedCarriers:
    async def test_the_event_is_dead_lettered_rather_than_left_pending(
        self, db: AsyncSession
    ):
        """Excluding it from the claim would leave it in the pending index for
        ever — the index the relay's own speed depends on — for work nothing
        will ever do.
        """
        gone = await _carrier(db, name="Gone Carrier", deleted=True)
        event = await _event(db, gone)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            return_value=[],
        ) as dispatch:
            await domain_event_relay.relay_once(db)

        dispatch.assert_not_called()
        await _reload(db, event)
        assert event.published_at is None
        assert event.failed_at is not None
        assert event.last_error == domain_event_relay.CARRIER_DELETED_ERROR
        # Zero attempts is what tells an operator this was a decision, not a
        # row that was tried five times and given up on.
        assert event.attempts == 0
        assert await _pending_ids(db) == []

    async def test_a_live_carriers_events_are_unaffected_by_a_deleted_neighbour(
        self, db: AsyncSession
    ):
        live = await _carrier(db, name="Live Carrier")
        gone = await _carrier(db, name="Gone Carrier", deleted=True)
        kept = await _event(db, live)
        dropped = await _event(db, gone)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            return_value=[],
        ) as dispatch:
            await domain_event_relay.relay_once(db)

        assert [call.args[1].id for call in dispatch.call_args_list] == [kept.id]
        await _reload(db, kept)
        await _reload(db, dropped)
        assert kept.published_at is not None
        assert dropped.failed_at is not None


class TestFailures:
    async def test_a_failed_dispatch_is_counted_and_explained(self, db: AsyncSession):
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=RuntimeError("broker unreachable"),
        ):
            await domain_event_relay.relay_once(db)

        await _reload(db, event)
        assert event.published_at is None, "a failed dispatch must not look done"
        assert event.failed_at is None, "one failure is not the end of the road"
        assert event.attempts == 1
        assert event.last_attempt_at is not None
        assert event.last_error == "RuntimeError: broker unreachable"

    async def test_an_exception_carrying_no_message_still_names_itself(
        self, db: AsyncSession
    ):
        """``f"{type(e).__name__}: {e}"`` over a bare TimeoutError writes
        "TimeoutError: " — an explanation naming nothing, in the column an
        operator opens precisely to find out what went wrong."""
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=TimeoutError(),
        ):
            await domain_event_relay.relay_once(db)

        await _reload(db, event)
        assert event.last_error == "TimeoutError"

    async def test_a_failed_event_backs_off_before_it_is_reconsidered(
        self, db: AsyncSession
    ):
        """Without the backoff, five 15s ticks spend the whole attempt budget
        inside a minute — so a broker blip dead-letters the entire outbox."""
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=RuntimeError("broker unreachable"),
        ) as dispatch:
            await domain_event_relay.relay_once(db)
            # The next tick, moments later.
            assert await domain_event_relay.relay_once(db) == 0
            assert dispatch.call_count == 1

            # Once the window has passed it is tried again.
            event.last_attempt_at = datetime.now(UTC) - (
                domain_event_relay.RETRY_BACKOFF + timedelta(seconds=1)
            )
            db.add(event)
            await db.flush()
            assert await domain_event_relay.relay_once(db) == 1
            assert dispatch.call_count == 2

        await _reload(db, event)
        assert event.attempts == 2

    async def test_a_first_attempt_is_never_delayed(self, db: AsyncSession):
        """The exempt side of the backoff. A guard that also held back rows
        nobody had tried yet would add five minutes to every event."""
        carrier = await _carrier(db, name="Relay Carrier")
        await _event(db, carrier)
        assert await domain_event_relay.relay_once(db) == 1

    async def test_the_attempt_budget_dead_letters_and_stops(self, db: AsyncSession):
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=RuntimeError("still broken"),
        ) as dispatch:
            for _ in range(domain_event_relay.MAX_ATTEMPTS):
                event.last_attempt_at = None
                db.add(event)
                await db.flush()
                await domain_event_relay.relay_once(db)

            await _reload(db, event)
            assert event.attempts == domain_event_relay.MAX_ATTEMPTS
            assert event.failed_at is not None
            assert event.published_at is None

            # Dead-lettered rows are out of the pending set for good; a relay
            # that kept retrying them would spin on the same failure for ever.
            assert await domain_event_relay.relay_once(db) == 0
            assert dispatch.call_count == domain_event_relay.MAX_ATTEMPTS

        assert await _pending_ids(db) == []

    async def test_one_bad_event_does_not_hold_up_the_rest_of_the_batch(
        self, db: AsyncSession
    ):
        """Head-of-line blocking here would mean a single malformed event
        stopping every other carrier's reactions until somebody noticed."""
        carrier = await _carrier(db, name="Relay Carrier")
        bad = await _event(db, carrier, event_type="mvr_completed")
        good = await _event(db, carrier, event_type="psp_completed")

        async def _dispatch(_db, event, **_kw):
            if event.id == bad.id:
                raise RuntimeError("nope")
            return []

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=_dispatch,
        ):
            assert await domain_event_relay.relay_once(db) == 2

        await _reload(db, bad)
        await _reload(db, good)
        assert bad.published_at is None
        assert bad.attempts == 1
        assert good.published_at is not None


class TestTheSoftTimeLimit:
    async def test_a_timeout_is_not_charged_to_the_events(self, db: AsyncSession):
        """A slow pass is the pass's fault, not the batch's.

        Counting it per event would spend two hundred healthy events' attempt
        budgets on one long run and dead-letter them for it — and a
        dead-lettered event is one nothing ever retries.
        """
        carrier = await _carrier(db, name="Relay Carrier")
        first = await _event(db, carrier, event_type="mvr_completed")
        second = await _event(db, carrier, event_type="psp_completed")

        async def _dispatch(_db, event, **_kw):
            if event.id == second.id:
                raise SoftTimeLimitExceeded()
            return []

        with patch.object(
            domain_event_relay,
            "dispatch_domain_event",
            new_callable=AsyncMock,
            side_effect=_dispatch,
        ):
            with pytest.raises(SoftTimeLimitExceeded):
                await domain_event_relay.relay_once(db)

        await _reload(db, first)
        await _reload(db, second)
        # Neither event is blamed: no attempt counted, no reason recorded.
        assert first.attempts == 0
        assert second.attempts == 0
        assert second.last_error is None
        # The one the pass never reached stays pending for the next tick.
        assert second.published_at is None
        assert await _pending_ids(db) == [second.id]

    async def test_what_was_already_dispatched_is_still_committed(
        self, db: AsyncSession
    ):
        """Throwing the record away would re-deliver every event this pass had
        already handed to a subscriber.

        The soft limit is an exception, not a kill — the hard limit is 30s
        further out — so there is time to record what happened, and no reason
        to spend a duplicate delivery instead. Recoverable is not the same as
        free.
        """
        carrier = await _carrier(db, name="Relay Carrier")
        first = await _event(db, carrier, event_type="mvr_completed")
        second = await _event(db, carrier, event_type="psp_completed")

        commits: list[None] = []
        original_commit = db.commit

        async def _spy():
            commits.append(None)
            await original_commit()

        async def _dispatch(_db, event, **_kw):
            if event.id == second.id:
                raise SoftTimeLimitExceeded()
            return []

        db.commit = _spy  # type: ignore[method-assign]
        try:
            with patch.object(
                domain_event_relay,
                "dispatch_domain_event",
                new_callable=AsyncMock,
                side_effect=_dispatch,
            ):
                with pytest.raises(SoftTimeLimitExceeded):
                    await domain_event_relay.relay_once(db)
        finally:
            db.commit = original_commit  # type: ignore[method-assign]

        assert commits == [None], "the pass gave up its record of what it did"
        await _reload(db, first)
        assert first.published_at is not None


def _close_coro(coro):
    coro.close()
    return 0


def _close_and_raise(coro):
    """Stand in for ``run_async``, closing the coroutine it was handed.

    Leaving it un-awaited is harmless to the assertion and noisy everywhere
    else — an unrelated test then fails on a "coroutine was never awaited"
    warning from whichever garbage collection happens to pick it up.
    """
    coro.close()
    raise RuntimeError("boom")


class TestTheCeleryTask:
    def test_it_does_nothing_without_redis_and_says_so_once(self, caplog):
        """The lock is the only thing keeping two beat ticks apart, so running
        without it would be a silent downgrade rather than an outage.

        Said once per process, not once per pass: a missing URL is a fact about
        the deployment, and at four passes a minute the tenth copy carries
        nothing the first did — into the log somebody opened to find out why
        events stopped moving.
        """
        domain_event_relay._warned_no_redis = False
        with (
            patch("src.settings.settings.get_settings") as get_settings,
            caplog.at_level("WARNING"),
        ):
            get_settings.return_value.REDIS_URL = None
            for _ in range(5):
                assert domain_event_relay.relay_domain_events() == 0

        # structlog puts the event name in a dict on ``record.msg``.
        said = [
            r
            for r in caplog.records
            if "relay_domain_events_skipped_no_redis" in str(r.msg)
        ]
        assert len(said) == 1

    def test_a_held_lock_skips_the_pass(self):
        with (
            patch("src.settings.settings.get_settings") as get_settings,
            patch("redis.from_url") as from_url,
            patch.object(
                domain_event_relay, "run_async", side_effect=_close_coro
            ) as run_async,
        ):
            get_settings.return_value.REDIS_URL = "redis://localhost:6379/0"
            from_url.return_value.set.return_value = False
            assert domain_event_relay.relay_domain_events() == 0
        run_async.assert_not_called()

    def test_the_lock_is_released_even_when_the_pass_raises(self):
        """A lock left behind stalls the relay for its whole TTL, and the relay
        stalling is every event-driven reaction stalling with it."""
        with (
            patch("src.settings.settings.get_settings") as get_settings,
            patch("redis.from_url") as from_url,
            patch.object(domain_event_relay, "run_async", side_effect=_close_and_raise),
        ):
            get_settings.return_value.REDIS_URL = "redis://localhost:6379/0"
            client = from_url.return_value
            client.set.return_value = True
            with pytest.raises(RuntimeError):
                domain_event_relay.relay_domain_events()
        client.delete.assert_called_once_with(domain_event_relay.LOCK_KEY)

    async def test_the_task_actually_reaches_the_pass(self, db: AsyncSession):
        """The glue between the Celery task and the work, which nothing else
        covers.

        Every other test here calls ``relay_once`` directly, and the two that
        drive the task stub ``run_async`` out — so between them, a task handing
        ``run_async`` the wrong coroutine would look entirely healthy, and beat
        is this task's only trigger.

        The coroutine is captured and awaited here rather than let through,
        because ``run_async`` drives a loop of its own and this test is already
        running in one. What it proves is the whole chain below the task:
        ``_relay_domain_events`` opens the worker's session and hands it to
        ``relay_once``, which publishes.
        """
        carrier = await _carrier(db, name="Task Carrier")
        event = await _event(db, carrier)
        await db.commit()

        captured = {}

        def _capture(coro):
            captured["coro"] = coro
            return 0

        with (
            patch("src.settings.settings.get_settings") as get_settings,
            patch("redis.from_url") as from_url,
            patch.object(domain_event_relay, "run_async", _capture),
            patch.object(domain_event_relay, "get_async_db", return_value=_db_ctx(db)),
        ):
            get_settings.return_value.REDIS_URL = "redis://localhost:6379/0"
            from_url.return_value.set.return_value = True
            domain_event_relay.relay_domain_events()
            assert await captured["coro"] == 1

        await _reload(db, event)
        assert event.published_at is not None
        # The lock is released even though the pass ran outside ``run_async``.
        from_url.return_value.delete.assert_called_once_with(
            domain_event_relay.LOCK_KEY
        )

    def test_the_lock_ttl_outlives_the_beat_interval(self):
        """Deliberately the opposite of ``poll_due_tasks``, and worth pinning
        because it reads like a bug. The lock is released in a ``finally``, so
        the TTL only bounds recovery from a killed worker; set under the pass's
        own duration it would expire mid-pass and let every tick start another.
        """
        from src.workers.celery_app import app

        interval = app.conf.beat_schedule["relay-domain-events"]["schedule"]
        assert domain_event_relay.LOCK_TTL_SECONDS > interval


class TestTheWholePipe:
    """One test that joins the two halves this workstream ships.

    Every other test here builds its ``DomainEvent`` by hand, and every test on
    the ``fleetmule-core`` side stops at the row. Both can pass over a pipe
    that does not connect: the relay reads columns the emitter never fills, or
    the emitter writes rows the claim's predicate excludes. What the ticket
    actually asks for is that something the platform *notices* reaches a
    subscriber, so this drives a real notification helper — the producer,
    configured the way production configures it — and then the real relay.
    """

    async def test_a_notification_becomes_an_event_the_relay_publishes(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.notification import UserNotification
        from fleetmule_core.models.notification_preferences import (
            NotificationEventType,
        )
        from fleetmule_core.models.user import User
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from fleetmule_core.services import notification_service

        carrier = await _carrier(db, name="Pipe Carrier")
        user = User(
            email="pipe-member@example.com",
            first_name="Pipe",
            last_name="Member",
            hashed_password="x",
        )
        await user.save(db)
        role = (
            await db.exec(select(CarrierRole).where(CarrierRole.name == "recruiter"))
        ).first()
        await UserCarrierRole(
            user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
        ).save(db)

        # The producer, called the way production calls it. Celery is stubbed
        # only so the fan-out's email/Telegram enqueues do not reach a broker;
        # the row this writes is untouched by that.
        with patch("celery.current_app.send_task"):
            await notification_service.notify_client_users_rbac(
                client_id=carrier.id,
                event_type=NotificationEventType.mvr_completed,
                title="MVR back",
                message="An MVR came back for a candidate.",
                db=db,
                entity_type="driver",
                entity_id=77,
                entity_name="Alex Driver",
            )
        await db.commit()

        # The consumer, unpatched, including the dispatch seam.
        assert await domain_event_relay.relay_once(db) == 1

        event = (await db.exec(select(DomainEvent).order_by(DomainEvent.id))).one()
        assert event.published_at is not None
        assert event.event_type == "mvr_completed"
        assert event.entity_type == "driver"
        assert event.entity_id == 77
        assert event.entity_name == "Alex Driver"
        assert event.source == "notify"
        # What a subscriber will read to decide whether this event is its
        # business, arriving through the whole pipe rather than assembled here.
        assert event.payload == {"priority": "normal"}

        # And the notification the event is about. The invariant is that these
        # two exist together; a pipe that produced one without the other would
        # satisfy every assertion above.
        notifications = (
            await db.exec(
                select(UserNotification).where(UserNotification.user_id == user.id)
            )
        ).all()
        assert len(notifications) == 1
        assert notifications[0].entity_id == 77


class TestTheTwoStepRelease:
    """This ships before the pin that makes it work, and beat cannot tell.

    The core release, its tag, the pin bump here and this code are four
    separate merges, and for part of that window ``fleetmule-core`` has no
    ``domain_events`` model. Nothing enforces the order — this repo's test job
    is disabled, so a branch that lands early still gets a green tick — and the
    consequence would be a ``ModuleNotFoundError`` traceback four times a
    minute in the log somebody opens to find out why events are not moving.
    """

    def test_it_no_ops_until_the_pin_carries_the_outbox(self, caplog):
        domain_event_relay._warned_no_outbox = False
        with (
            patch.object(domain_event_relay, "_outbox_available", return_value=False),
            patch.object(domain_event_relay, "run_async") as run_async,
            caplog.at_level("ERROR"),
        ):
            for _ in range(4):
                assert domain_event_relay.relay_domain_events() == 0

        run_async.assert_not_called()
        said = [
            r
            for r in caplog.records
            if "relay_domain_events_outbox_missing" in str(r.msg)
        ]
        assert len(said) == 1, "one line per process, not one per tick"

    def test_the_check_says_yes_when_the_outbox_is_there(self):
        """The other side of the guard.

        A check that answered "no" for the wrong reason — a typo in the module
        path, say — would switch the relay off permanently and keep logging the
        same reassuring remedy. Asserting ``True`` is safe in every window this
        file can run in: the module-level import at the top means the whole
        file fails to collect when the model is absent, so by the time this
        line executes the outbox is present by construction.
        """
        assert domain_event_relay._outbox_available() is True


class TestEnqueuing:
    """Which Celery task a dispatch becomes, and on what delay.

    The two runners are not interchangeable: one costs a model call against the
    carrier's allowance and one does not, and they sit on different queues. The
    mode on the dispatch is the only thing that decides between them.
    """

    def _dispatch(self, **overrides):
        from src.services.event_trigger_dispatch import Dispatch

        return Dispatch(
            **{
                "task_id": 7,
                "run_id": 8,
                "event_id": 9,
                "mode": "deterministic",
                "handler": "hiring_step_blocked_post",
                "countdown": 0,
                **overrides,
            }
        )

    def test_a_deterministic_dispatch_goes_to_the_handler_runner(self):
        from src.workers.tasks import event_handler_runner

        with patch.object(
            event_handler_runner.execute_event_handler, "apply_async"
        ) as send:
            assert domain_event_relay._send(self._dispatch()) == "execute_event_handler"

        send.assert_called_once_with(args=[7, 8, 9])

    def test_an_llm_dispatch_goes_to_the_agent_runner_after_the_coalescing_delay(self):
        """The delay is the point: a burst about one candidate should be read by
        one run that can see all of it, not three each seeing a third."""
        from src.workers.tasks import event_agent_runner

        with patch.object(
            event_agent_runner.execute_event_agent, "apply_async"
        ) as send:
            assert (
                domain_event_relay._send(
                    self._dispatch(mode="llm", handler=None, countdown=120)
                )
                == "execute_event_agent"
            )

        send.assert_called_once_with(args=[7, 8, 9], countdown=120)

    def test_the_deterministic_path_is_not_delayed(self):
        """A handler that opens a task should not wait out an agent's window."""
        from src.workers.tasks import event_handler_runner

        with patch.object(
            event_handler_runner.execute_event_handler, "apply_async"
        ) as send:
            domain_event_relay._send(self._dispatch(countdown=120))

        assert "countdown" not in send.call_args.kwargs


class TestTheRedisClient:
    async def test_one_client_serves_the_whole_pass_and_is_closed(
        self, db: AsyncSession
    ):
        """A client per event is a connection pool per event.

        ``dispatch_domain_event`` runs once per row, so building the client
        there minted up to ``BATCH_SIZE`` of them every 15 seconds and closed
        none. The pass owns one instead, and releases it however it ends.

        Deliberately does not stub the seam: the call that used to build the
        extra clients is *inside* it, so a test that patches it over cannot
        tell one client from four.
        """
        carrier = await _carrier(db, name="Relay Carrier")
        for _ in range(3):
            await _event(db, carrier)

        client = AsyncMock()
        with patch.object(
            domain_event_relay, "_dispatch_redis", return_value=client
        ) as factory:
            assert await domain_event_relay.relay_once(db) == 3

        assert factory.call_count == 1
        client.aclose.assert_awaited_once()

    async def test_that_client_is_what_every_dispatch_receives(self, db: AsyncSession):
        carrier = await _carrier(db, name="Relay Carrier")
        for _ in range(3):
            await _event(db, carrier)

        client = AsyncMock()
        with (
            patch.object(domain_event_relay, "_dispatch_redis", return_value=client),
            patch.object(
                domain_event_relay,
                "dispatch_domain_event",
                new_callable=AsyncMock,
                return_value=[],
            ) as dispatch,
        ):
            assert await domain_event_relay.relay_once(db) == 3

        assert dispatch.call_count == 3
        assert {call.kwargs["redis"] for call in dispatch.call_args_list} == {client}

    async def test_the_client_is_released_even_when_the_pass_times_out(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, name="Relay Carrier")
        await _event(db, carrier)

        client = AsyncMock()

        async def _dispatch(_db, _event, **_kw):
            raise SoftTimeLimitExceeded()

        with (
            patch.object(domain_event_relay, "_dispatch_redis", return_value=client),
            patch.object(domain_event_relay, "dispatch_domain_event", _dispatch),
            pytest.raises(SoftTimeLimitExceeded),
        ):
            await domain_event_relay.relay_once(db)

        client.aclose.assert_awaited_once()

    async def test_a_failure_closing_it_does_not_undo_the_pass(self, db: AsyncSession):
        """By then the events are dispatched and committed. Reporting a
        closed-socket error as a relay failure would re-deliver every one."""
        carrier = await _carrier(db, name="Relay Carrier")
        event = await _event(db, carrier)

        client = AsyncMock()
        client.aclose.side_effect = OSError("connection reset")

        with (
            patch.object(domain_event_relay, "_dispatch_redis", return_value=client),
            patch.object(
                domain_event_relay,
                "dispatch_domain_event",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            assert await domain_event_relay.relay_once(db) == 1

        await _reload(db, event)
        assert event.published_at is not None

    async def test_no_client_is_a_working_state(self, db: AsyncSession):
        """Redis absent costs coalescing, not correctness — the run row's unique
        index is the actual guarantee."""
        carrier = await _carrier(db, name="Relay Carrier")
        await _event(db, carrier)

        with (
            patch.object(domain_event_relay, "_dispatch_redis", return_value=None),
            patch.object(
                domain_event_relay,
                "dispatch_domain_event",
                new_callable=AsyncMock,
                return_value=[],
            ) as dispatch,
        ):
            assert await domain_event_relay.relay_once(db) == 1

        assert dispatch.call_args.kwargs["redis"] is None
