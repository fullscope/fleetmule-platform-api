"""Draining the domain-event outbox.

``fleetmule-core`` writes a ``domain_events`` row inside the transaction that
made the thing happen. This is the other half: a beat task that reads the
unpublished rows out of band and hands them to whatever subscribes.

Splitting it in two is the point. The emitter cannot enqueue Celery work
itself, because a message published from inside an open transaction is a
message that survives the rollback — the classic "we told an agent about a
driver update that never committed". Writing a row instead, and dispatching
only what is committed, is what makes an event provable.

**At-least-once, deliberately.** Each pass enqueues and *then* commits
``published_at``, in one transaction with whatever bookkeeping the subscribers
wrote. A worker dying in between re-delivers on the next pass, which is the
recoverable direction; committing first and enqueuing after would lose the
dispatch entirely with the row marked done. Every subscriber must therefore be
idempotent. The guarantee stops at the broker: a message Redis accepted and
then lost is gone, exactly as it is for every other task here.

**No reaper, unlike ``scheduled_task_runs``.** A claim is a row lock inside an
uncommitted transaction, so a worker that dies mid-pass releases everything it
held the moment its connection drops — there is no ``running`` state for a
crash to strand a row in, and nothing to reset afterwards.

**Stays on the default Celery queue.** It is DB-only — a claim, a fan-out of
``send_task`` calls, a commit — and it is what *wakes* the agent workers.
Routing it behind them would mean a queue busy with multi-minute agent runs
also stops the delivery of the events that start the next ones.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

if TYPE_CHECKING:  # ``fleetmule_core`` model imports stay inside the functions
    from fleetmule_core.models.domain_event import DomainEvent

logger = structlog.get_logger()

LOCK_KEY = "relay_domain_events:lock"

#: Crash bound, not a concurrency bound. The lock is released in a ``finally``,
#: so a pass that finishes normally frees it immediately whatever this says;
#: the TTL only decides how long a worker killed mid-pass keeps the relay idle.
#: It is therefore deliberately *longer* than the beat interval, unlike
#: ``scheduler.poll_due_tasks``. A TTL under a pass's own duration would expire
#: the lock while the pass is still running and let every tick start another —
#: survivable, because ``SKIP LOCKED`` keeps two passes off each other's rows,
#: but it turns the lock into decoration. Worse, the ``finally`` that releases
#: it carries no ownership token, so the expired pass would then delete a lock
#: another pass now holds.
#:
#: So it is bounded by the pass's own ceiling rather than by a guess: the hard
#: ``time_limit`` is the longest a pass can run, and the TTL matches it. The
#: task decorator below takes these constants rather than repeating the
#: numbers, so raising a limit and forgetting the TTL cannot happen quietly —
#: which is the decoration this comment warns about, and nothing at runtime
#: would notice it.
RELAY_SOFT_TIME_LIMIT_SECONDS = 60
RELAY_HARD_TIME_LIMIT_SECONDS = 90
LOCK_TTL_SECONDS = RELAY_HARD_TIME_LIMIT_SECONDS

#: Rows claimed per pass. At the 15s beat that is a ceiling of 800 events a
#: minute; a pass that comes back full is logged, because a relay that is
#: behind looks exactly like a relay with nothing to do.
BATCH_SIZE = 200

#: How long a failed event waits before the relay reconsiders it.
#:
#: Without this the whole attempt budget is spent inside a minute: the usual
#: reason dispatch fails is that the broker is unreachable, which fails *every*
#: event identically, so a blip lasting five ticks would dead-letter the entire
#: outbox. Five attempts spread over five-minute gaps means roughly twenty
#: minutes of sustained failure before anything is given up on, and a genuinely
#: broken single event still costs only its own retries.
RETRY_BACKOFF = timedelta(minutes=5)

#: Failed dispatches before a row is given up on: ``failed_at`` is set and
#: nothing retries it again. There is no tooling for these — the surface is the
#: ``domain_event_dead_lettered`` error log, and a query for
#: ``failed_at IS NOT NULL AND attempts > 0``.
MAX_ATTEMPTS = 5

#: ``last_error`` for a row the relay declined to dispatch rather than failed to.
#: ``attempts`` separates the two: a skip never attempted anything, so
#: ``failed_at IS NOT NULL AND attempts = 0`` is exactly this case.
CARRIER_DELETED_ERROR = "carrier soft-deleted before the event was published"

#: Whether the outbox-unavailable error has already been said in this process.
_warned_no_outbox = False

#: Whether the missing-Redis warning has already been said in this process.
#:
#: It is a fact about the deployment, not about the pass, and this pass runs
#: four times a minute — so without the latch a misconfigured worker writes
#: 5,760 identical lines a day into the log somebody would be reading to find
#: out why events stopped moving.
_warned_no_redis = False


def _outbox_available() -> bool:
    """Whether the pinned ``fleetmule-core`` actually has the outbox.

    This arrives in three merges — the core change and its release tag, then a
    pin bump here, then this code — and until the middle one lands the model
    does not exist at the version this repo installs. Beat does not know that:
    it would
    fire the task every 15 seconds and collect a ``ModuleNotFoundError``
    traceback each time, four a minute, in the log somebody would be reading to
    find out why events were not moving.

    Nothing enforces the merge order either — this repo's test job is disabled,
    so a branch that lands before the pin bump gets a green tick. So the
    question is asked rather than assumed, and answered once per process.
    """
    try:
        import fleetmule_core.models.domain_event  # noqa: F401
    except ModuleNotFoundError:
        # Narrower than ``ImportError`` on purpose. "The module is not there"
        # is the pin case and the remedy below is right for it. A module that
        # *is* there and fails to import is a broken release, and the remedy
        # would be wrong — so that one propagates instead of being quietly
        # relabelled.
        return False
    return True


async def dispatch_domain_event(db: AsyncSession, event: DomainEvent) -> list[str]:
    """Hand *event* to its subscribers; return the Celery task names enqueued.

    Empty today. Nothing subscribes to domain events yet — the trigger catalog
    and the event-driven agent runs that read this outbox are
    fleetmule-agents#155, and they extend this function rather than adding a
    second relay. Shipping the drain first is what keeps the outbox from
    accumulating a backlog of stale events for that change to wake up into.

    *db* is the session holding the claim, and passing it is the point rather
    than a convenience: a subscriber's own bookkeeping — the run row that says
    which event triggered it, and the unique constraint that makes a redelivery
    a no-op — has to commit in the same transaction as ``published_at``. On a
    session of its own it would commit separately, and a crash between the two
    would leave a run recorded for an event still marked pending, or the
    reverse.

    Raising is how a subscriber says "not delivered": the caller counts the
    attempt, records the reason and retries the row on a later pass.
    """
    return []


@app.task(
    name="src.workers.tasks.domain_event_relay.relay_domain_events",
    soft_time_limit=RELAY_SOFT_TIME_LIMIT_SECONDS,
    time_limit=RELAY_HARD_TIME_LIMIT_SECONDS,
)
def relay_domain_events() -> int:
    """Publish one batch of pending domain events. Returns how many were handled.

    Redis ``SET NX`` keeps two beat ticks — or the two halves of a rolling
    deploy — from doing the same pass. It is belt and braces: the claim below
    uses ``FOR UPDATE SKIP LOCKED``, so concurrent passes take disjoint rows
    rather than duplicating each other. The lock just stops them trying.
    """
    global _warned_no_outbox, _warned_no_redis

    import redis

    from src.settings.settings import get_settings

    if not _outbox_available():
        if not _warned_no_outbox:
            logger.error(
                "relay_domain_events_outbox_missing",
                remedy=(
                    "bump the fleetmule-core pin in pyproject.toml to a release "
                    "carrying domain_events; until then no event is written or "
                    "published and nothing is lost"
                ),
            )
            _warned_no_outbox = True
        return 0

    settings = get_settings()
    if not settings.REDIS_URL:
        if not _warned_no_redis:
            logger.warning("relay_domain_events_skipped_no_redis")
            _warned_no_redis = True
        return 0

    r = redis.from_url(settings.REDIS_URL)
    if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
        logger.debug("relay_domain_events_skipped_locked")
        return 0

    try:
        return run_async(_relay_domain_events())
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            logger.debug("redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True)


async def _relay_domain_events() -> int:
    async with get_async_db() as db:
        return await relay_once(db)


async def relay_once(db: AsyncSession) -> int:
    """One claim-dispatch-commit pass on a session the caller owns.

    Split from the Celery task so a test can drive the real thing rather than a
    reimplementation of it.
    """
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.domain_event import DomainEvent
    from fleetmule_core.services.domain_event_service import truncate_error

    now = datetime.now(UTC)

    # The claim. ``SKIP LOCKED`` rather than plain ``FOR UPDATE``: a second
    # pass must move on to other rows, not block and then process the same
    # ones once the first commits. The locks are held until this function's
    # commit, which is what makes the claim last as long as the work does.
    #
    # No join here, even though the carrier check below wants one: PostgreSQL
    # refuses ``FOR UPDATE`` over an outer join, and locking the carrier rows
    # too would have the relay contending with ordinary carrier writes.
    stmt = (
        select(DomainEvent)
        .where(
            col(DomainEvent.published_at).is_(None),
            col(DomainEvent.failed_at).is_(None),
            # A row that has just failed waits out its backoff. First attempts
            # (``last_attempt_at IS NULL``) are never delayed.
            (
                col(DomainEvent.last_attempt_at).is_(None)
                | (col(DomainEvent.last_attempt_at) <= now - RETRY_BACKOFF)
            ),
        )
        .order_by(col(DomainEvent.id))
        .limit(BATCH_SIZE)
        .with_for_update(skip_locked=True)
    )
    events = list((await db.execute(stmt)).scalars().all())
    if not events:
        # Silent: this runs four times a minute and an idle pass has nothing to
        # say. Logging it would bury the passes that do.
        return 0

    # Carriers that still exist. A soft-deleted carrier's events are dropped at
    # the relay rather than left pending, because "excluded from the claim"
    # means they sit in the partial index forever — the index the relay's own
    # speed depends on — for work nothing will ever do. Dropping is terminal,
    # which is safe only because nothing un-deletes a carrier: there is no
    # restore path in either repo. Adding one means revisiting this.
    live_client_ids = set(
        (
            await db.execute(
                select(col(Carrier.id)).where(
                    col(Carrier.id).in_({e.client_id for e in events}),
                    col(Carrier.deleted_at).is_(None),
                )
            )
        )
        .scalars()
        .all()
    )

    published = 0
    skipped = 0
    failed = 0
    dead_lettered = 0
    timed_out: SoftTimeLimitExceeded | None = None

    for event in events:
        if event.client_id not in live_client_ids:
            event.failed_at = now
            event.last_error = CARRIER_DELETED_ERROR
            db.add(event)
            skipped += 1
            continue

        try:
            # A savepoint, because the seam is handed *this* session so a
            # subscriber can write its bookkeeping in the same transaction as
            # ``published_at``. Without one, a subscriber whose exception is a
            # database error — an IntegrityError on its own "already handled
            # this" row, a lost connection — aborts the transaction, and every
            # statement after it raises ``PendingRollbackError``: the
            # ``db.add(event)`` recording the failure, the rest of the batch,
            # and the commit below. Nothing persists, so ``attempts`` never
            # rises, the backoff never engages, and the same batch is
            # re-claimed and re-failed on every tick for ever.
            #
            # It also bounds a *plain* exception: whatever the subscriber
            # inserted before raising is still in the session and would be
            # committed below, leaving half-written bookkeeping behind an event
            # recorded as undelivered — which the retry then duplicates.
            async with db.begin_nested():
                enqueued = await dispatch_domain_event(db, event)
        except SoftTimeLimitExceeded as exc:
            # The pass ran out of time; this event did nothing wrong. Counting
            # it — and the rest of the batch behind it — as failures would
            # spend two hundred healthy events' attempt budgets on one slow
            # run and dead-letter them for it. So the batch stops here and the
            # rest stay pending for the next tick, untouched.
            #
            # What has already been dispatched is committed below *when the
            # signal lands here*, which is not the common case and must not be
            # read as a guarantee. The worker is prefork, so the soft limit
            # arrives as SIGUSR1 and CPython raises it in whatever frame the
            # main thread happens to be executing; while this pass is parked on
            # database I/O — its dominant state — that frame belongs to the
            # event loop rather than to this ``try``. ``run_async`` handles
            # exactly that: the coroutine is cancelled, the commit below never
            # runs, the transaction rolls back, and every event this pass had
            # already handed to a subscriber is re-delivered next tick.
            #
            # That is recoverable and only that — delivery is at-least-once and
            # consumers are idempotent — but it is the ordinary outcome, not
            # the exceptional one. Breaking rather than counting the batch as
            # failed is still right: it costs nothing in the case the signal
            # does land here, and in the case it does not, nothing this branch
            # writes survives anyway.
            timed_out = exc
            break
        except Exception as exc:  # noqa: BLE001 — recorded on the row, retried
            event.attempts += 1
            event.last_attempt_at = now
            event.last_error = truncate_error(exc)
            if event.attempts >= MAX_ATTEMPTS:
                event.failed_at = now
                dead_lettered += 1
                logger.error(
                    "domain_event_dead_lettered",
                    event_id=event.id,
                    client_id=event.client_id,
                    event_type=event.event_type,
                    # Enough to find the record this was about. Never
                    # ``entity_name``: it is the one field on the row allowed
                    # to hold a person's name, and a log is not a place that
                    # was reviewed for one.
                    entity_type=event.entity_type,
                    entity_id=event.entity_id,
                    attempts=event.attempts,
                    last_error=event.last_error,
                )
            db.add(event)
            failed += 1
            continue

        event.published_at = now
        event.last_attempt_at = now
        db.add(event)
        published += 1
        if enqueued:
            logger.debug(
                "domain_event_published",
                event_id=event.id,
                event_type=event.event_type,
                enqueued=enqueued,
            )

    # After the enqueues, never before — see the module docstring.
    await db.commit()

    handled = published + skipped + failed
    logger.info(
        "domain_event_relay_pass",
        claimed=len(events),
        published=published,
        skipped_carrier_deleted=skipped,
        # Every failure this pass, and — a subset of them, not a separate
        # group — the ones that exhausted their budget and will not be tried
        # again.
        failed=failed,
        dead_lettered=dead_lettered,
        # The signal that the relay is behind rather than merely busy. A full
        # batch means there was more waiting than one pass can take.
        batch_full=len(events) == BATCH_SIZE,
    )

    if timed_out is not None:
        logger.warning(
            "domain_event_relay_timed_out",
            claimed=len(events),
            handled_before_timeout=handled,
            # Left pending, deliberately: the next tick claims them again.
            unreached=len(events) - handled,
        )
        raise timed_out

    return handled
