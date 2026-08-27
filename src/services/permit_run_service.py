"""The authoritative record of a permit request that is in flight.

Before this module the only trace of "we are ordering a permit for this
vehicle right now" was the Celery task id handed back to whoever asked. That
is not a record: it is keyed by task, so nothing could answer "is a request
already running for this vehicle and portal?" — the question the permit page
needs in order to show *Processing*, and the question the duplicate guard
needs in order not to enrol (and pay for) the same vehicle twice. A request
placed from one surface was therefore invisible to every other one; a permit
ordered in chat left the permit page still offering *Get Permit*.

Staleness
---------
A run is believed to be active only while it is queued/running *and* young
enough — and the two statuses are young for different reasons, measured on
different clocks.

A *running* row is bounded by how long the browser task may take, from
``started_at``: the worker has the job, so the only thing that stops it
writing an outcome is dying. :data:`RUNNING_STALE_AFTER`.

A *queued* row has not started, and the wait before it does is a property of
the queue rather than of this run. The ``permits`` queue is served by a single
``--pool=solo`` worker shared with ``clearinghouse``, each job up to its own
``time_limit``, so a handful of vehicles ordered together — or a renewal sweep
— puts hours between enqueue and start. Measuring a queued run against the
running bound would fail it while its message is still sitting in the broker,
and a false failure is not a cosmetic one: the row stops blocking, the user is
told it failed, they order again, and *both* messages eventually run — two
enrolments with the state and two charges, the exact duplicate this module
exists to prevent. So a queued run is bounded by :data:`QUEUED_STALE_AFTER`,
measured from ``created_at`` and long by design. Waiting costs only "you
cannot re-order this one yet", which is the safe direction to fail in.

The messages carry the same bound as an ``expires``, so the broker and the row
stop believing in a queued run at the same moment rather than merely at
similar ones: a message that outlives its row is discarded by the worker
instead of executing against a run somebody has already been told is dead.

The bound is derived at read time rather than depending on a sweep having run,
so it holds even if the sweep is broken or has not fired yet.
:func:`expire_stale_permit_runs` then closes the rows so they stop lying about
their state; it is a tidy-up, not the guarantee.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.permit import (
    PermitRun,
    PermitRunSource,
    PermitRunStatus,
    PermitType,
)
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

ACTIVE_STATUSES = (PermitRunStatus.queued, PermitRunStatus.running)

#: How long a *running* row is believed, measured from ``started_at``. The
#: browser task's own ``time_limit`` is 600 s; ``PermitRun.STALE_AFTER`` is
#: sized against it and is the same number, read from the model so the bound
#: and the reason for it stay in one place.
RUNNING_STALE_AFTER: timedelta = PermitRun.STALE_AFTER

#: How long a *queued* row is believed, measured from ``created_at``. This is
#: a bound on broker wait, not on work, so it is deliberately far longer than
#: :data:`RUNNING_STALE_AFTER` — see the module docstring for why failing a
#: run that is still waiting is the expensive direction.
QUEUED_STALE_AFTER: timedelta = timedelta(hours=12)


def _active_clause():
    """Rows a reader should still believe are going to produce a result.

    One authority. :func:`expire_stale_permit_runs` closes the complement of
    this rather than restating it, so a bound changed here cannot leave the
    sweep expiring rows the readers still trust — or worse, the other way
    round, where the sweep fails a run the caller is about to be handed.

    ``started_at`` is written by :func:`mark_run_running` and so is always set
    on a running row; the coalesce covers the row that somehow is not, which
    falls back to the queued clock instead of being read as infinitely old.
    """
    now = datetime.now(UTC)
    running = (PermitRun.status == PermitRunStatus.running) & (
        func.coalesce(PermitRun.started_at, PermitRun.created_at)
        >= now - RUNNING_STALE_AFTER
    )
    queued = (PermitRun.status == PermitRunStatus.queued) & (
        PermitRun.created_at >= now - QUEUED_STALE_AFTER
    )
    return running | queued


#: Most runs one listing will return. A carrier can in principle have one
#: active run per vehicle per portal, so an unscoped list is bounded by fleet
#: size rather than by anything the caller sent — and this list is read by a
#: model, which pays for every row on every later turn of the conversation.
#: Truncating costs nothing that matters: the guard that refuses a duplicate
#: reads :func:`find_active_run` for one vehicle + portal and is never
#: truncated, so a run missing from a full page is still refused a second
#: request.
MAX_ACTIVE_RUNS_RETURNED = 200


async def active_permit_runs(
    db: AsyncSession,
    *,
    carrier_id: int,
    vehicle_id: int | None = None,
) -> list[PermitRun]:
    """Runs that are genuinely still going, newest first.

    The permit page renders one *Processing* card per row returned here, so
    the freshness bound matters as much as the status: a run abandoned by a
    dead worker must drop out on its own rather than pinning a spinner to the
    page until somebody notices.

    At most :data:`MAX_ACTIVE_RUNS_RETURNED` rows; pass ``vehicle_id`` to scope
    it, which is what every caller needing completeness does.
    """
    stmt = select(PermitRun).where(
        PermitRun.client_id == carrier_id,
        _active_clause(),
    )
    if vehicle_id is not None:
        stmt = stmt.where(PermitRun.vehicle_id == vehicle_id)
    stmt = stmt.order_by(PermitRun.created_at.desc()).limit(MAX_ACTIVE_RUNS_RETURNED)

    runs = list((await db.execute(stmt)).scalars().all())
    if len(runs) == MAX_ACTIVE_RUNS_RETURNED:
        logger.warning(
            "permit_runs_listing_truncated",
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            limit=MAX_ACTIVE_RUNS_RETURNED,
        )
    return runs


async def find_active_run(
    db: AsyncSession,
    *,
    vehicle_id: int,
    permit_type: PermitType,
) -> PermitRun | None:
    """The in-flight run for one vehicle + portal, if there is one.

    Not carrier-scoped on purpose: a vehicle belongs to exactly one carrier,
    the caller has already established that the vehicle is theirs, and adding
    ``client_id`` here would let a request whose carrier context disagrees
    with the vehicle's owner slip past the uniqueness this exists to read.

    That rests on a vehicle never changing carrier while a run is live, which
    nothing enforces — so callers that echo the run back to a user compare
    ``run.client_id`` against their own and refuse a mismatch rather than
    handing one carrier another's run id.
    """
    stmt = (
        select(PermitRun)
        .where(
            PermitRun.vehicle_id == vehicle_id,
            PermitRun.permit_type == permit_type,
            _active_clause(),
        )
        .order_by(PermitRun.created_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalars().first()


#: Most rows one :func:`expire_stale_permit_runs` call will close. The
#: per-vehicle call can only ever match one row; the bound is for the sweep,
#: whose backlog is unbounded in principle — nothing has closed these rows
#: before, so a first run after an outage could match everything ever
#: abandoned. The sweep runs every 10 minutes and drains what it does not
#: finish.
EXPIRE_BATCH_SIZE = 500


async def expire_stale_permit_runs(
    db: AsyncSession,
    *,
    vehicle_id: int | None = None,
    permit_type: PermitType | None = None,
) -> int:
    """Close runs whose worker died without writing a terminal status.

    Two callers, for two different reasons. :func:`start_permit_run` calls it
    scoped to one vehicle + portal because it has to: the partial unique index
    knows nothing about the freshness cutoff, so an abandoned row would reject
    the new insert even though every reader has already stopped believing it.
    The beat sweep calls it unscoped, to stop the stored status being a claim
    nobody ever retracts.

    Returns how many rows were closed; a return equal to
    :data:`EXPIRE_BATCH_SIZE` means there were more and the next call will take
    them.
    """
    stmt = select(PermitRun).where(
        PermitRun.status.in_(ACTIVE_STATUSES),
        ~_active_clause(),
    )
    if vehicle_id is not None:
        stmt = stmt.where(PermitRun.vehicle_id == vehicle_id)
    if permit_type is not None:
        stmt = stmt.where(PermitRun.permit_type == permit_type)
    stmt = stmt.order_by(PermitRun.created_at.asc()).limit(EXPIRE_BATCH_SIZE)

    stale = list((await db.execute(stmt)).scalars().all())
    if not stale:
        return 0

    now = datetime.now(UTC)
    for run in stale:
        # The two statuses failed at different points and the operator can act
        # on the difference: a run that never started was dropped before the
        # portal was touched and is safe to place again, while one that did
        # start may have enrolled the vehicle before it died.
        never_started = run.status == PermitRunStatus.queued
        run.status = PermitRunStatus.failed
        run.finished_at = now
        run.error_message = (
            "The permit request waited too long to start and was never sent "
            "to the portal. It is safe to request it again."
            if never_started
            else "The permit request stopped without reporting a result — it "
            "may or may not have reached the portal."
        )
        db.add(run)
    await db.commit()

    logger.info(
        "permit_runs_expired",
        count=len(stale),
        batch_full=len(stale) == EXPIRE_BATCH_SIZE,
    )
    return len(stale)


async def start_permit_run(
    db: AsyncSession,
    *,
    carrier_id: int,
    vehicle_id: int,
    permit_type: PermitType,
    source: PermitRunSource,
    requested_by: int | None = None,
    is_retry: bool = False,
) -> tuple[PermitRun, bool]:
    """Claim the right to run a permit request for one vehicle + portal.

    Returns ``(run, created)``. ``created is False`` means a request was
    already in flight and the caller must return *that* run rather than
    dispatching a second one — every caller path here can enrol the vehicle
    with the state and charge the carrier's card, so a duplicate is a real
    charge and a real second registration, not a wasted round trip.

    The read-then-insert below can be lost by two concurrent callers, so the
    ``IntegrityError`` branch is the one that actually holds — and it is the
    likely path in practice, because the race this guards is a user pressing
    *Get Permit* on a permit the assistant is already ordering.

    Losing the insert has two outcomes. Usually the winner is still running,
    and it is returned. Rarely the winner reaches a terminal state in the
    moment between our insert failing and our reading it back, which leaves
    nothing running and nothing to hand back — so the claim is attempted once
    more rather than failing a request that should simply have succeeded.
    """
    for final_attempt in (False, True):
        await expire_stale_permit_runs(
            db, vehicle_id=vehicle_id, permit_type=permit_type
        )

        existing = await find_active_run(
            db, vehicle_id=vehicle_id, permit_type=permit_type
        )
        if existing is not None:
            return existing, False

        run = PermitRun(
            client_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
            status=PermitRunStatus.queued,
            source=source,
            requested_by=requested_by,
            is_retry=is_retry,
        )
        db.add(run)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            winner = await find_active_run(
                db, vehicle_id=vehicle_id, permit_type=permit_type
            )
            if winner is not None:
                logger.info(
                    "permit_run_deduplicated",
                    vehicle_id=vehicle_id,
                    permit_type=str(permit_type),
                    winner_run_id=winner.id,
                    losing_source=str(source),
                )
                return winner, False
            if final_attempt:
                # Two losses with nothing running to show for either is not a
                # race any more; let it surface rather than looping.
                raise
            logger.info(
                "permit_run_claim_retrying",
                vehicle_id=vehicle_id,
                permit_type=str(permit_type),
                reason="the run that blocked the insert finished before we read it",
            )
            continue

        await db.refresh(run)
        logger.info(
            "permit_run_started",
            run_id=run.id,
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=str(permit_type),
            source=str(source),
            is_retry=is_retry,
        )
        return run, True

    raise AssertionError("unreachable: the loop returns or raises on both passes")


async def attach_task_id(db: AsyncSession, run_id: int, task_id: str) -> None:
    """Record which Celery task is carrying out a run."""
    run = await db.get(PermitRun, run_id)
    if run is None:
        return
    run.celery_task_id = task_id
    db.add(run)
    await db.commit()


async def get_run_by_task_id(db: AsyncSession, task_id: str) -> PermitRun | None:
    """The run a Celery task is carrying out, if it was recorded.

    Ordered rather than just limited: nothing constrains ``celery_task_id`` to
    be unique, and an unordered ``LIMIT 1`` over a duplicate would pick a
    different row on different calls.
    """
    stmt = (
        select(PermitRun)
        .where(PermitRun.celery_task_id == task_id)
        .order_by(PermitRun.id.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalars().first()


async def mark_run_running(db: AsyncSession, run: PermitRun) -> PermitRun:
    run.status = PermitRunStatus.running
    run.started_at = datetime.now(UTC)
    db.add(run)
    await db.commit()
    await db.refresh(run)
    return run


async def finish_permit_run(
    db: AsyncSession,
    run: PermitRun,
    *,
    success: bool,
    failure: dict | None = None,
) -> PermitRun:
    """Land a run in its terminal state.

    ``error_message`` takes the failure summary's one-line ``title`` and never
    a raw exception string: it is rendered to the operator, and the technical
    text belongs in ``failure_summary["evidence"]`` and the worker logs.
    """
    run.status = PermitRunStatus.succeeded if success else PermitRunStatus.failed
    run.finished_at = datetime.now(UTC)
    if not success:
        run.failure_summary = failure or None
        title = (failure or {}).get("title")
        run.error_message = str(title) if title else "The permit request failed."
    db.add(run)
    await db.commit()
    await db.refresh(run)

    logger.info(
        "permit_run_finished",
        run_id=run.id,
        vehicle_id=run.vehicle_id,
        permit_type=str(run.permit_type),
        status=str(run.status),
    )
    return run


async def fail_permit_run_by_id(db: AsyncSession, run_id: int, *, message: str) -> None:
    """Close a run that never made it to a worker.

    Its own path — ``finish_permit_run`` wants the worker's structured failure
    summary, and a run that died before dispatch has none to give.
    """
    run = await db.get(PermitRun, run_id)
    if run is None:
        return
    run.status = PermitRunStatus.failed
    run.finished_at = datetime.now(UTC)
    run.error_message = message
    db.add(run)
    await db.commit()
