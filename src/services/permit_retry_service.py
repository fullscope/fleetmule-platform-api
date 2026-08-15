"""Scheduled second attempts at permit requests that failed on the portal.

When a state portal is the reason a permit request failed — it timed out, went
down, never rendered a page the flow needed — running the identical request
later is genuinely likely to work, and asking the operator to sit and re-click
until it does is not a product. So the failure modal offers to do it for them,
and this module owns the promise: creating it, listing it, cancelling it, and
handing due jobs to the permits worker.

The schedule lives in Postgres rather than on a Celery countdown deliberately.
A countdown dies with the broker; a row survives a redeploy, can be shown in
the UI, and can be cancelled.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import (
    PermitRetryJob,
    PermitRetryStatus,
    PermitType,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

# What the failure modal offers, and the only delay the UI can ask for today.
DEFAULT_RETRY_DELAY_MINUTES = 30

# Bounds for an explicitly requested delay. The floor keeps a "retry" from
# hammering a portal that is still down; the ceiling keeps a job from sitting
# in the queue long enough that the operator has forgotten they asked for it.
MIN_RETRY_DELAY_MINUTES = 5
MAX_RETRY_DELAY_MINUTES = 24 * 60

# How long after dispatch a job stays interesting to the web client. Long
# enough to cover the worst-case run (Oregon's enrollment + PDF propagation
# wait is ~15 min), short enough that yesterday's retries don't reopen a modal.
ACTIVE_WINDOW_AFTER_DISPATCH = timedelta(hours=2)


async def schedule_retry(
    db: AsyncSession,
    *,
    carrier_id: int,
    vehicle_id: int,
    permit_type: PermitType,
    user_id: int | None,
    delay_minutes: int = DEFAULT_RETRY_DELAY_MINUTES,
    failure_category: str | None = None,
    failure_title: str | None = None,
) -> PermitRetryJob:
    """Promise to run this permit request again in *delay_minutes*.

    Idempotent per (carrier, vehicle, portal): a second request while one is
    still pending returns the existing job untouched rather than stacking two
    runs against the same portal. Operators do double-click, and two
    simultaneous enrollments on a state portal is exactly the duplicate we
    spend the rest of this codebase avoiding.

    The vehicle row is locked first because that idempotency is a read followed
    by an insert. A double-click puts both requests in flight at once, and
    unlocked they both read "nothing pending" and both insert — the duplicate
    the check exists to prevent. Locking serialises them so the second one
    reads the first one's row. (SQLite ignores FOR UPDATE; the tests that run
    on it are single-threaded, so there is nothing to serialise there.)
    """
    delay = max(MIN_RETRY_DELAY_MINUTES, min(delay_minutes, MAX_RETRY_DELAY_MINUTES))

    await db.execute(select(Vehicle).where(Vehicle.id == vehicle_id).with_for_update())

    existing = (
        (
            await db.execute(
                select(PermitRetryJob).where(
                    PermitRetryJob.client_id == carrier_id,
                    PermitRetryJob.vehicle_id == vehicle_id,
                    PermitRetryJob.permit_type == permit_type,
                    PermitRetryJob.status == PermitRetryStatus.pending,
                )
            )
        )
        .scalars()
        .first()
    )
    if existing is not None:
        logger.info(
            "permit_retry_already_scheduled",
            job_id=existing.id,
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=str(permit_type),
        )
        return existing

    job = PermitRetryJob(
        client_id=carrier_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=PermitRetryStatus.pending,
        scheduled_for=datetime.now(UTC) + timedelta(minutes=delay),
        requested_by=user_id,
        source_failure_category=(failure_category or None),
        source_failure_title=(failure_title or None),
    )
    await job.save(db)
    logger.info(
        "permit_retry_scheduled",
        job_id=job.id,
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        permit_type=str(permit_type),
        scheduled_for=job.scheduled_for.isoformat(),
        delay_minutes=delay,
    )
    return job


async def list_active_retry_jobs(
    db: AsyncSession,
    *,
    carrier_id: int,
    vehicle_id: int | None = None,
) -> list[PermitRetryJob]:
    """Retries worth showing: still pending, or dispatched recently.

    The dispatched half is what lets the web client deliver a retry's outcome:
    it learns the Celery task id from here and then watches that task like any
    other permit request, wherever the operator happens to be in the app.
    """
    cutoff = datetime.now(UTC) - ACTIVE_WINDOW_AFTER_DISPATCH
    stmt = select(PermitRetryJob).where(
        PermitRetryJob.client_id == carrier_id,
        (PermitRetryJob.status == PermitRetryStatus.pending)
        | (
            (PermitRetryJob.status == PermitRetryStatus.dispatched)
            & (PermitRetryJob.dispatched_at >= cutoff)
        ),
    )
    if vehicle_id is not None:
        stmt = stmt.where(PermitRetryJob.vehicle_id == vehicle_id)
    stmt = stmt.order_by(PermitRetryJob.scheduled_for.asc())
    return list((await db.execute(stmt)).scalars().all())


async def cancel_retry_job(db: AsyncSession, job: PermitRetryJob) -> PermitRetryJob:
    """Withdraw a pending retry. Dispatched jobs are left alone — they are
    already running, and killing a browser session mid-enrollment is how
    duplicate portal registrations happen."""
    if job.status == PermitRetryStatus.pending:
        job.status = PermitRetryStatus.cancelled
        await job.save(db)
        logger.info("permit_retry_cancelled", job_id=job.id)
    return job


async def cancel_pending_retries_for(
    db: AsyncSession,
    *,
    carrier_id: int,
    vehicle_id: int,
    permit_type: PermitType,
) -> int:
    """Drop pending retries made moot by a successful manual attempt.

    Called when the operator gets the permit themselves before the scheduled
    retry fires. Leaving the job would re-run an enrollment the portal has
    already accepted.
    """
    jobs = (
        (
            await db.execute(
                select(PermitRetryJob).where(
                    PermitRetryJob.client_id == carrier_id,
                    PermitRetryJob.vehicle_id == vehicle_id,
                    PermitRetryJob.permit_type == permit_type,
                    PermitRetryJob.status == PermitRetryStatus.pending,
                )
            )
        )
        .scalars()
        .all()
    )
    for job in jobs:
        job.status = PermitRetryStatus.cancelled
        await job.save(db)
    if jobs:
        logger.info(
            "permit_retries_superseded",
            count=len(jobs),
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=str(permit_type),
        )
    return len(jobs)


async def claim_due_retry_jobs(
    db: AsyncSession, limit: int = 25
) -> list[PermitRetryJob]:
    """Return pending jobs whose moment has passed, marked dispatched.

    Marking happens here, before the Celery message is sent, so a sweep that
    overlaps the previous one cannot dispatch the same job twice. The cost of
    the ordering is that a job whose ``send_task`` then fails is marked
    dispatched without a task id — the caller resets those.
    """
    now = datetime.now(UTC)
    jobs = (
        (
            await db.execute(
                select(PermitRetryJob)
                .where(
                    PermitRetryJob.status == PermitRetryStatus.pending,
                    PermitRetryJob.scheduled_for <= now,
                )
                .order_by(PermitRetryJob.scheduled_for.asc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )

    for job in jobs:
        job.status = PermitRetryStatus.dispatched
        job.dispatched_at = now
        await job.save(db)
    return list(jobs)
