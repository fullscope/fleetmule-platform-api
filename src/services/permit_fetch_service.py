"""Lifecycle rules for "fetch inventory" job rows.

A ``PermitInventoryFetch`` row is only ever moved out of ``pending`` /
``in_progress`` by the Celery task that owns it — which means a task that never
runs (revoked while queued, worker down, message lost on a restart) or that dies
mid-run (deploy, OOM kill) leaves the row live forever.  The UI then shows
"Queued…" indefinitely and, worse, the duplicate-run guard in
``start_inventory_fetch`` keeps returning 409, so the portal is locked out until
someone edits the database.

The rules for spotting that wreckage live here because both sides need them: the
API endpoint (so a dead run can't block a new one) and the beat sweeper in
``workers.tasks.permit_sync`` (so it self-heals without anyone clicking).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.integrations.permits.http_base import PermitFailureSummary
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitType,
)
from sqlmodel import select

logger = structlog.get_logger(__name__)

# A cancel is cooperative: the worker polls the flag between units and inside
# every long portal call, so a live run acknowledges one within ~35s. Past this
# window nothing is polling — the task was revoked before it ever started (a
# revoked task can never close its own row) or its worker is gone.
CANCEL_ACK_TIMEOUT = timedelta(minutes=10)

# A queued run that no worker has claimed by now is not going to be. The window
# is generous because the browser worker is single-slot (``--pool=solo``): a
# fetch can legitimately sit in the queue behind another portal run, and
# ``fetch_full_inventory``'s own hard time limit is one hour.
PENDING_START_TIMEOUT = timedelta(hours=2)

# Celery kills ``fetch_full_inventory`` at its 1h ``time_limit``, so a run still
# ``in_progress`` past that (plus slack for the terminal write) has no worker
# behind it. New York is exempt — it parks ``in_progress`` for hours while it
# waits for OSCAR's emailed CSV, and ``sweep_stale_hut_requests`` owns it.
IN_PROGRESS_TIMEOUT = timedelta(minutes=75)

ACTIVE_FETCH_STATUSES = (PermitFetchStatus.pending, PermitFetchStatus.in_progress)

# Terminal states. A task that finds its row here was closed by someone else
# while it sat in the queue, so it must not reopen the run.
CLOSED_FETCH_STATUSES = (
    PermitFetchStatus.completed,
    PermitFetchStatus.failed,
    PermitFetchStatus.cancelled,
)


def portal_label(permit_type: str) -> str:
    """Human-readable portal name from the registry (falls back to the enum)."""
    try:
        from fleetmule_core.integrations.permits.registry import get_portal

        return get_portal(permit_type).name
    except Exception:
        return str(permit_type).replace("_", " ").title()


def _age(moment: datetime | None, now: datetime) -> timedelta | None:
    """Elapsed time since ``moment``, tolerating a naive timestamp from SQLite."""
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return now - moment


def stale_reason(
    fetch: PermitInventoryFetch, *, now: datetime | None = None
) -> str | None:
    """Why this run is wreckage, or ``None`` while it may still be running.

    Deliberately conservative: every window is well past the point where a live
    worker would have written *something* to the row, so a slow-but-healthy run
    is never mistaken for a dead one.
    """
    if fetch.status not in ACTIVE_FETCH_STATUSES:
        return None
    now = now or datetime.now(UTC)

    if fetch.cancel_requested:
        # Any worker write bumps ``updated_at``, so this measures "nothing has
        # touched the row since the cancel was recorded" — not merely "the run
        # is old".
        idle = _age(fetch.updated_at or fetch.created_at, now)
        if idle is not None and idle > CANCEL_ACK_TIMEOUT:
            return "cancel_unacknowledged"

    if fetch.status == PermitFetchStatus.pending:
        queued = _age(fetch.created_at, now)
        if queued is not None and queued > PENDING_START_TIMEOUT:
            return "never_started"
        return None

    if fetch.permit_type == PermitType.new_york:
        return None
    running = _age(fetch.started_at or fetch.created_at, now)
    if running is not None and running > IN_PROGRESS_TIMEOUT:
        return "worker_lost"
    return None


def stale_failure(fetch: PermitInventoryFetch, reason: str) -> PermitFailureSummary:
    """User-facing summary for a run closed because nothing was running it.

    Phrased as "this run is gone, start another" — the operator did nothing
    wrong and the portal is not at fault, so it carries no ``portal_issue``.
    """
    label = portal_label(str(fetch.permit_type))
    action = f"Run Fetch Inventory again to start a fresh {label} run."
    if reason == "never_started":
        return PermitFailureSummary(
            title=f"{label} inventory fetch never started",
            detail=(
                "The run was queued but no worker ever picked it up, so it was "
                "closed to free the portal for a new fetch."
            ),
            category="worker_unavailable",
            suggested_action=action,
        )
    return PermitFailureSummary(
        title=f"{label} inventory fetch stopped before it finished",
        detail=(
            "The run was interrupted part-way through — its worker was "
            "restarted or shut down — so it was closed to free the portal for "
            "a new fetch. Any units already pulled were kept."
        ),
        category="worker_lost",
        suggested_action=action,
    )


async def sweep_stale_fetches(db) -> list[tuple[PermitInventoryFetch, str]]:
    """Close every run nothing is executing any more; return what was closed.

    Runs from two places, because a stranded run has to clear itself without
    anyone noticing it first: the beat sweeper (steady state) and API startup
    (a deploy is both when this wreckage gets created — workers are killed
    mid-run — and the moment an operator expects a stuck portal to come back).
    Idempotent, so the two racing is fine.
    """
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    result = await db.execute(
        select(PermitInventoryFetch).where(
            PermitInventoryFetch.status.in_(ACTIVE_FETCH_STATUSES)
        )
    )
    closed: list[tuple[PermitInventoryFetch, str]] = []
    for fetch in result.scalars().all():
        reason = stale_reason(fetch)
        if reason is None:
            continue
        close_stale_fetch(fetch, reason)
        await fetch.save(db)

        # Mirror onto the config the portal card reads, so the card drops the
        # error the dead run left behind instead of showing it indefinitely.
        config_result = await db.execute(
            select(CarrierPermitConfig).where(
                CarrierPermitConfig.client_id == fetch.client_id,
                CarrierPermitConfig.permit_type == fetch.permit_type,
            )
        )
        config = config_result.scalars().first()
        if config is not None:
            config.last_sync_status = str(fetch.status)
            config.last_sync_error = fetch.error_message
            await config.save(db)

        closed.append((fetch, reason))
    return closed


def close_stale_fetch(fetch: PermitInventoryFetch, reason: str) -> None:
    """Stamp the terminal state onto a stale run in place (caller saves).

    Always sets ``cancel_requested``: the original task may still be sitting in
    the queue, and every entry point checks that flag before doing any portal
    work — so a late delivery bails instead of starting a second run against a
    row that has already been closed.
    """
    was_cancelled = fetch.cancel_requested
    fetch.cancel_requested = True
    fetch.completed_at = datetime.now(UTC)
    if was_cancelled:
        # The user asked for this; showing them a failure would be a lie.
        fetch.status = PermitFetchStatus.cancelled
        fetch.error_message = None
        fetch.failure_summary = None
        return
    failure = stale_failure(fetch, reason)
    fetch.status = PermitFetchStatus.failed
    fetch.error_message = failure.headline()[:2000]
    fetch.failure_summary = failure.to_dict()


# ---------------------------------------------------------------------------
# Starting a run
# ---------------------------------------------------------------------------

# At most one fetch per portal every 10 minutes, measured from the most recent
# run's start (falling back to when it was queued). The duplicate-run guard
# already covers a run that is still pending/in_progress; this additionally
# blocks rapid re-triggers after one has finished.
INVENTORY_FETCH_COOLDOWN = timedelta(minutes=10)


class FetchBlocked(Exception):
    """A fetch cannot be started right now, and why.

    Carries the reason as data rather than as an HTTP error so both callers can
    use it: the endpoint turns ``already_running`` into 409 and ``cooling_down``
    into 429, while the daily sweep just skips the portal and records the reason
    in its run output.
    """

    def __init__(self, reason: str, *, retry_after: timedelta | None = None) -> None:
        self.reason = reason
        self.retry_after = retry_after
        super().__init__(reason)


async def prepare_inventory_fetch(
    db,
    *,
    client_id: int,
    permit_type: PermitType,
    requested_by: int | None,
    notify_on_complete: bool = False,
    audit_on_complete: bool = False,
) -> PermitInventoryFetch:
    """Create (or reuse) the job row for a new inventory fetch.

    The shared half of "start a fetch", so the permits screen and the daily
    sweep cannot drift on the two rules that keep a single-slot browser queue
    from being buried:

    1. **One live run per portal.** A pending/in_progress row that is still
       plausibly running blocks a second (``already_running``). One that is
       wreckage — revoked while queued, or a worker that died mid-fetch — is
       closed here instead of blocking the portal forever, the same thing the
       beat sweeper does on its own schedule.
    2. **A cooldown after the last run.** Ten minutes from the most recent run's
       start (``cooling_down``). A cancelled run is exempt: cancelling is how an
       operator frees the portal up, and charging them the full window
       afterwards would defeat it — and the run they stopped did a fraction of
       the portal work a completed one does.

    Raises :class:`FetchBlocked` rather than an HTTP error; the caller decides
    what a block means. Does not dispatch — see
    :func:`dispatch_inventory_fetch`.
    """
    existing_result = await db.execute(
        select(PermitInventoryFetch)
        .where(
            PermitInventoryFetch.client_id == client_id,
            PermitInventoryFetch.permit_type == permit_type,
            PermitInventoryFetch.status.in_(ACTIVE_FETCH_STATUSES),
        )
        .order_by(PermitInventoryFetch.id.desc())
    )
    for existing in existing_result.scalars().all():
        reason = stale_reason(existing)
        if reason is None:
            raise FetchBlocked("already_running")
        close_stale_fetch(existing, reason)
        await existing.save(db)
        logger.info(
            "permit_inventory_fetch_stale_closed",
            client_id=client_id,
            permit_type=permit_type,
            fetch_id=existing.id,
            reason=reason,
            status=str(existing.status),
        )

    recent_result = await db.execute(
        select(PermitInventoryFetch)
        .where(
            PermitInventoryFetch.client_id == client_id,
            PermitInventoryFetch.permit_type == permit_type,
        )
        .order_by(PermitInventoryFetch.id.desc())
        .limit(1)
    )
    recent = recent_result.scalars().first()
    if recent is not None and recent.status != PermitFetchStatus.cancelled:
        last_triggered = recent.started_at or recent.created_at
        if last_triggered is not None:
            if last_triggered.tzinfo is None:
                last_triggered = last_triggered.replace(tzinfo=UTC)
            elapsed = datetime.now(UTC) - last_triggered
            if elapsed < INVENTORY_FETCH_COOLDOWN:
                raise FetchBlocked(
                    "cooling_down", retry_after=INVENTORY_FETCH_COOLDOWN - elapsed
                )

    # New York's fetch is one record per carrier (routing keys off carrier id,
    # not a per-run id), so re-running reuses the same row instead of piling up
    # history — reset it in place. Every other portal keeps a row per run.
    fetch = None
    if permit_type == PermitType.new_york:
        prior_result = await db.execute(
            select(PermitInventoryFetch)
            .where(
                PermitInventoryFetch.client_id == client_id,
                PermitInventoryFetch.permit_type == permit_type,
            )
            .order_by(PermitInventoryFetch.id.desc())
            .limit(1)
        )
        fetch = prior_result.scalars().first()

    if fetch is not None:
        fetch.status = PermitFetchStatus.pending
        fetch.notify_on_complete = notify_on_complete
        fetch.audit_on_complete = audit_on_complete
        fetch.requested_by = requested_by
        fetch.cancel_requested = False
        fetch.error_message = None
        fetch.failure_summary = None
        fetch.started_at = None
        fetch.completed_at = None
        fetch.total_count = 0
        fetch.processed_count = 0
        fetch.matched_count = 0
        fetch.document_count = 0
        fetch.celery_task_id = None
    else:
        fetch = PermitInventoryFetch(
            client_id=client_id,
            permit_type=permit_type,
            status=PermitFetchStatus.pending,
            notify_on_complete=notify_on_complete,
            audit_on_complete=audit_on_complete,
            requested_by=requested_by,
        )
    await fetch.save(db)
    return fetch


async def dispatch_inventory_fetch(db, fetch: PermitInventoryFetch) -> str | None:
    """Send the Celery message for a prepared fetch row; return its task id.

    New York OSCAR returns its inventory asynchronously as an emailed CSV
    ("Request Vehicle List (HUT)"), so it runs a two-phase flow: phase 1 fires
    the request and leaves the job ``in_progress``; the inbound CSV (or the
    timeout sweeper) completes it. Every other portal lists synchronously.

    Deliberately takes no ``countdown``/``eta``. ``fetch_full_inventory`` runs
    with ``acks_late=False``, so a delayed message is acked the moment the
    worker receives it and then held in that worker's memory until it is due —
    a deploy or restart in between drops it silently, with the job row left
    ``pending`` until the stale sweeper writes it off. Spreading work belongs in
    *when the sender runs* (the sweep's per-carrier slot), not in a delay on the
    message.
    """
    from src.workers.celery_app import app as celery_app

    permit_type = fetch.permit_type
    if permit_type == PermitType.new_york:
        task_name = "src.workers.tasks.permit_sync.request_hut_vehicle_list"
        args = [fetch.id, fetch.client_id, fetch.requested_by]
    else:
        task_name = "src.workers.tasks.permit_sync.fetch_full_inventory"
        args = [fetch.id, fetch.client_id, str(permit_type), fetch.requested_by]

    task = celery_app.send_task(task_name, args=args, queue="permits")
    task_id = task.id if task is not None else None
    if task_id:
        fetch.celery_task_id = task_id
        await fetch.save(db)
    return task_id
