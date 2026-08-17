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


def is_retry_eligible_failure(failure_category: str | None) -> bool:
    """Server-side re-derivation of whether a failure may be auto-retried.

    B4c: ``POST /portal/retries`` used to trust whatever the React failure
    modal sent — there was no server-side check at all, so a direct API call
    could schedule an unattended re-run of *any* failure, including one that
    happened at or after cart/checkout where a payment may already have been
    submitted. This re-derives the verdict from ``failure_category`` against
    the same authoritative portal-side/retry-eligible code table the worker
    uses to build ``failure.retry_eligible`` in the first place
    (``_PORTAL_SIDE_ERROR_CODES`` in
    ``src.workers.tasks.permit_automation``, corrected by B4a/B4b to exclude
    every mid-checkout code and ``automation_interrupted``) — never the
    client's own say-so.

    A missing/blank category is treated as NOT eligible: silence is not a
    portal-issue claim, and defaulting open here would just reopen the hole
    this function exists to close.

    Note this is intentionally conservative in the other direction too: a
    handful of portal-specific classifiers (Kentucky's ``captcha_failed`` /
    ``sso_incomplete`` and friends) build their own
    ``PermitFailureSummary(portal_issue=...)`` directly and use category
    codes that are not part of this table, so a legitimately portal-side
    failure from one of those flows will also be rejected here. Given the
    failure mode being guarded against is a double-charge, erring toward
    "no automatic retry" for an edge case is the correct trade — the
    operator can always ask again once the portal is back.
    """
    from src.workers.tasks.permit_automation import _PORTAL_SIDE_ERROR_CODES

    if not failure_category:
        return False
    return failure_category in _PORTAL_SIDE_ERROR_CODES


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

    This claim is a single transaction: ``SELECT ... FOR UPDATE SKIP LOCKED``,
    mutate every claimed row in memory, and commit once. That is what makes
    the claim atomic across overlapping 2-minute beat sweeps — the old
    implementation did a plain ``SELECT`` followed by a per-row ``.save()``
    (which commits on every row), so two sweeps racing the same due job could
    both read it as pending before either one wrote ``dispatched``, and both
    would go on to dispatch it — duplicate enrollment on the portal.
    ``FOR UPDATE`` alone is not enough either: without ``SKIP LOCKED`` a
    second sweeper would simply block on the first sweeper's row lock and
    then claim the *same* row once the first transaction commits, instead of
    moving on to the next batch — so both fixes are required together.

    NOTE ON TEST COVERAGE: SQLite (used by the test suite) has no row-level
    locking — ``FOR UPDATE SKIP LOCKED`` is accepted but is a silent no-op,
    and SQLite's single database-level writer lock serialises all writers
    regardless. So the concurrent-sweep-skips-locked-rows guarantee this
    function exists for is only meaningfully exercised against Postgres. What
    *is* portable and covered here is the single-commit, claim-once
    semantics: two sequential calls to this function never return the same
    job id, and a job whose window has not opened yet is left untouched.
    """
    now = datetime.now(UTC)
    stmt = (
        select(PermitRetryJob)
        .where(
            PermitRetryJob.status == PermitRetryStatus.pending,
            PermitRetryJob.scheduled_for <= now,
        )
        .order_by(PermitRetryJob.scheduled_for.asc())
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    jobs = (await db.execute(stmt)).scalars().all()

    for job in jobs:
        job.status = PermitRetryStatus.dispatched
        job.dispatched_at = now
        db.add(job)

    if jobs:
        await db.commit()
        for job in jobs:
            await db.refresh(job)

    return list(jobs)
