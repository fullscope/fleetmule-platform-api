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

# How long a job may sit `dispatched` with no `celery_task_id` before the
# sweep assumes the worker that claimed it died before it could hand off to
# Celery, and gives it back. Comfortably longer than the couple of DB
# round-trips between the claim commit and the celery_task_id write ever
# take (see reap_stranded_retry_jobs), short enough that a genuinely stuck
# job does not sit invisible for long.
STRANDED_RETRY_JOB_TIMEOUT = timedelta(minutes=15)


def is_retry_eligible_failure(failure_category: str | None) -> bool:
    """SECOND, defense-in-depth check on a failure category — not the gate.

    B4c/review-round-2: the PRIMARY eligibility gate on ``POST
    /portal/retries`` is the worker's own ``failure.retry_eligible`` verdict
    for the *specific run* being retried, read off that run's Celery task
    result via the required ``task_id`` (see ``schedule_permit_retry`` in
    ``permit_portal.py``). A category string alone cannot be the primary
    gate: it is easy for a caller to spoof, and — more fundamentally — it
    structurally cannot encode *operation-scoped* ineligibility (the same
    category can be safely retryable during an ordinary document fetch and
    never retryable during a payment run, e.g. the CTC past-due-fee task
    always sets ``retry_offer=False`` regardless of category). Only the
    per-run task result captures that.

    This function is what runs *after* the task result already said
    ``retry_eligible=True``, checking that run's own ``failure.category`` (not
    anything client-supplied) against the same portal-side code table the
    worker uses to build that verdict in the first place
    (``_PORTAL_SIDE_ERROR_CODES`` in ``src.workers.tasks.permit_automation``,
    corrected by B4a/B4b to exclude every mid-checkout code and
    ``automation_interrupted``, and extended to include ``captcha_failed``/
    ``unknown`` so it agrees with categories real portal clients already
    mark portal-side). Both checks must pass. Belt and suspenders: if the
    primary gate is ever wrong for a category this table excludes, this
    still blocks it; if this table is ever stale for a category the primary
    gate already approved, the primary gate still caught the
    operation-scoped case that mattered.

    ``ambiguous_response`` is deliberately NOT in that table (review round
    3): its own emitters (Oregon/NM/NY/CTC "could not confirm the result")
    warn that a payment may already have gone through, so this table is the
    only backstop against auto-retrying it today — see the comment on
    ``_PORTAL_SIDE_ERROR_CODES`` itself for the full reasoning.

    A missing/blank category is treated as NOT eligible: silence is not a
    portal-issue claim, and defaulting open here would just reopen the hole
    this function exists to close.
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
        # No post-commit refresh: the session is expire_on_commit=False (see
        # CLAUDE.md), so `job.status`/`job.dispatched_at` are already valid
        # on the in-memory objects the caller gets back — refreshing here
        # would just be an extra round-trip per claimed row for no benefit.
        await db.commit()

    return list(jobs)


async def reap_stranded_retry_jobs(db: AsyncSession) -> int:
    """Close out jobs a worker died before it could hand off to Celery.

    ``claim_due_retry_jobs`` marks a job ``dispatched`` and commits *before*
    ``send_task`` runs (see ``_process_permit_retries`` in
    ``workers/tasks/permit_retry.py``) — that ordering is what makes the
    claim itself atomic (B3). But it opens a narrow window: if the sweep
    worker dies between ``send_task`` succeeding and the ``celery_task_id``
    write-back (SIGKILL, an OOM kill, an ECS rolling deploy landing
    mid-sweep), the job is left ``dispatched`` with ``celery_task_id``
    permanently ``NULL`` — invisible to the beat sweep (only looks at
    ``pending``) and to the web client's poll (keys off ``celery_task_id``).

    This must NEVER reset such a job back to ``pending``. ``send_task``
    succeeding means the broker message may already exist and a worker may
    already be running it (or about to) — we cannot tell, from here, whether
    the death happened before or after the broker accepted the message. Re-
    queuing risks a second, concurrent enrolment/payment run for the same
    job: exactly the duplicate this codebase exists to prevent. The only
    safe move is to close the job out permanently and tell the operator, the
    same way a genuine failure would, so they can ask again if they still
    want it.

    NOTE ON STATUS: ``PermitRetryStatus`` (fleetmule_core) has no ``failed``
    value today — only ``pending``/``dispatched``/``cancelled`` — and adding
    one requires a core Alembic migration (``ALTER TYPE ... ADD VALUE``),
    out of scope for this api-only change. ``cancelled`` is reused as the
    closest existing terminal state: ``claim_due_retry_jobs`` only ever
    claims ``pending`` rows, so a ``cancelled`` job can never be
    re-dispatched, and it drops out of ``list_active_retry_jobs`` like any
    other closed job. A follow-up core change should add a proper ``failed``
    status so the reaper (and the UI) can tell "the operator withdrew this"
    apart from "this was stranded and reaped".

    Call this from the same periodic sweep that dispatches due jobs, before
    ``claim_due_retry_jobs`` — reaped jobs never re-enter the pool, so this
    ordering is only about keeping the sweep's own bookkeeping tidy, not
    about giving a reaped job a second chance.
    """
    from fleetmule_core.integrations.permits.registry import portal_display_name
    from fleetmule_core.models.driver import Vehicle
    from fleetmule_core.services.notification_service import (
        notify_permit_retry_result,
    )

    cutoff = datetime.now(UTC) - STRANDED_RETRY_JOB_TIMEOUT
    stmt = select(PermitRetryJob).where(
        PermitRetryJob.status == PermitRetryStatus.dispatched,
        PermitRetryJob.celery_task_id.is_(None),
        PermitRetryJob.dispatched_at < cutoff,
    )
    jobs = (await db.execute(stmt)).scalars().all()

    if not jobs:
        return 0

    for job in jobs:
        job.status = PermitRetryStatus.cancelled
        db.add(job)
    await db.commit()

    logger.warning(
        "permit_retry_stranded_jobs_reaped",
        count=len(jobs),
        job_ids=[job.id for job in jobs],
    )

    for job in jobs:
        if job.requested_by is None:
            continue
        try:
            vehicle = await db.get(Vehicle, job.vehicle_id)
            await notify_permit_retry_result(
                db,
                user_id=job.requested_by,
                client_id=job.client_id,
                vehicle_id=job.vehicle_id,
                permit_type=str(job.permit_type),
                portal_label=portal_display_name(str(job.permit_type)),
                unit_number=vehicle.unit_number if vehicle else None,
                succeeded=False,
                failure_headline=(
                    "We lost track of this retry before it could run — "
                    "please ask again if you still need it."
                ),
            )
        except Exception as exc:  # noqa: BLE001 — notification must not break the reaper
            logger.warning(
                "permit_retry_stranded_notification_failed",
                job_id=job.id,
                error=str(exc),
            )

    # notify_permit_retry_result only db.add()s + flush()es the notification
    # row — it relies on the caller to commit. Without this, every stranded-
    # job notification created above would be flushed then rolled back when
    # the session closes, and the operator would never actually see it.
    await db.commit()

    return len(jobs)
