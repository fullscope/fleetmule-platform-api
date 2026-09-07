"""Celery tasks: run the permit requests operators asked us to retry later.

Two tasks, deliberately split:

``process_permit_retries``
    Beat sweep. Closes out (never re-queues — see ``reap_stranded_retry_jobs``)
    any job stranded ``dispatched`` with no ``celery_task_id`` by a previous
    sweep's worker dying mid-handoff, then claims jobs whose scheduled
    moment has passed and hands each to the permits queue. Runs on the
    ordinary worker — it does no browser work, only bookkeeping.

``run_permit_retry``
    The retry itself, on the permits (browser) queue. It reuses the same
    document-fetch coroutine a manual "Get Permit" runs, so the result payload
    the web client polls is byte-for-byte the shape it already understands —
    and then it notifies the operator who asked, because nobody is watching
    the screen 30 minutes later.
"""

from __future__ import annotations

import structlog
from fleetmule_core.integrations.permits.failure_capture import capture_permit_run

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

_RETRY_TASK_NAME = "src.workers.tasks.permit_retry.run_permit_retry"


@app.task(
    name="src.workers.tasks.permit_retry.process_permit_retries",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_permit_retries() -> int:
    """Dispatch every scheduled permit retry whose moment has arrived."""
    return run_async(_process_permit_retries())


async def _process_permit_retries() -> int:
    from fleetmule_core.models.permit import PermitRetryStatus

    from src.services.permit_retry_service import (
        claim_due_retry_jobs,
        reap_stranded_retry_jobs,
    )

    dispatched = 0
    async with get_async_db() as db:
        # Close out (never re-queue) any job a previous sweep's worker died
        # before it could hand off to Celery (dispatched, celery_task_id
        # still NULL, past the stranded timeout). send_task may already have
        # reached the broker, so re-queuing risks a second concurrent run —
        # the reaper marks it terminal and notifies the operator instead.
        await reap_stranded_retry_jobs(db)

        jobs = await claim_due_retry_jobs(db)
        for job in jobs:
            try:
                task = app.send_task(_RETRY_TASK_NAME, args=[job.id], queue="permits")
            except Exception as exc:  # noqa: BLE001 — one bad job must not stop the sweep
                # Put it back so the next sweep tries again: a job marked
                # dispatched with no task id would otherwise be invisible to
                # both the worker and the UI.
                logger.warning(
                    "permit_retry_dispatch_failed", job_id=job.id, error=str(exc)
                )
                job.status = PermitRetryStatus.pending
                job.dispatched_at = None
                await job.save(db)
                continue

            job.celery_task_id = task.id if task is not None else None
            await job.save(db)
            dispatched += 1
            logger.info(
                "permit_retry_dispatched",
                job_id=job.id,
                carrier_id=job.client_id,
                vehicle_id=job.vehicle_id,
                permit_type=str(job.permit_type),
                task_id=job.celery_task_id,
            )

    return dispatched


@app.task(
    name=_RETRY_TASK_NAME,
    bind=True,
    # Same reasoning as get_permit_document_browser: this can enrol a vehicle
    # on a state portal, so an automatic Celery retry would risk a duplicate
    # registration. One attempt; the operator can schedule another.
    max_retries=0,
    soft_time_limit=540,
    time_limit=600,
    queue="permits",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_permit_retry(self, job_id: int) -> dict:
    """Re-run a permit request that failed on the portal's side."""
    # This drives `_get_document_browser` + `_finalize_permit_result` directly
    # rather than dispatching `get_permit_document_browser`, so it does not
    # inherit that task's capture scope and needs its own — otherwise the
    # ticket for a *retry* failure, which is the one engineering most wants to
    # see, would be the only one filed without a screenshot or a log.
    with capture_permit_run():
        return run_async(
            _run_permit_retry(job_id, task_id=getattr(self.request, "id", None))
        )


async def _run_permit_retry(job_id: int, *, task_id: str | None) -> dict:
    from fleetmule_core.models.permit import PermitRetryJob

    from src.workers.tasks.permit_automation import (
        _close_run_record,
        _finalize_permit_result,
        _get_document_browser,
        _open_run_record,
        _unexpected_failure_result,
    )

    async with get_async_db() as db:
        job = await db.get(PermitRetryJob, job_id)
        if job is None:
            logger.warning("permit_retry_job_missing", job_id=job_id)
            return {"success": False, "error": "retry_job_missing", "message": ""}
        carrier_id = job.client_id
        vehicle_id = job.vehicle_id
        permit_type = str(job.permit_type)
        user_id = job.requested_by

    logger.info(
        "permit_retry_running",
        job_id=job_id,
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
    )

    # This task drives `_get_document_browser` directly rather than dispatching
    # `get_permit_document_browser`, so it does not inherit that task's run
    # bookkeeping either — and a retry is exactly the run an operator is most
    # likely to be watching the permit page for.
    run_id = await _open_run_record(
        carrier_id=carrier_id,
        permit_type=permit_type,
        vehicle_id=vehicle_id,
        user_id=user_id or 0,
        task_id=task_id,
        auto_retry=True,
    )

    result: dict = {}
    try:
        try:
            result = await _get_document_browser(
                carrier_id,
                permit_type,
                vehicle_id,
                # The retry runs as the operator who asked for it; 0 only when
                # the user record was deleted in the meantime, which the
                # document writer tolerates.
                user_id or 0,
                task_id=task_id,
                auto_retry=True,
            )
        except Exception as exc:
            logger.error(
                "permit_retry_failed",
                job_id=job_id,
                carrier_id=carrier_id,
                error=str(exc),
                exc_info=True,
            )
            result = await _unexpected_failure_result(
                exc,
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                user_id=user_id or 0,
                task_id=task_id,
                auto_retry=True,
            )
        else:
            result = await _finalize_permit_result(
                result,
                carrier_id=carrier_id,
                permit_type=permit_type,
                vehicle_id=vehicle_id,
                user_id=user_id or 0,
                task_id=task_id,
                auto_retry=True,
            )
    finally:
        # In `finally` rather than after the block: `_finalize_permit_result`
        # and `_unexpected_failure_result` both talk to the database and to
        # Linear, and either one raising would otherwise leave the run
        # claiming to be running until the staleness cutoff caught it.
        await _close_run_record(run_id, result)

    await _notify_retry_outcome(
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        user_id=user_id,
        result=result,
    )
    return result


async def _notify_retry_outcome(
    *,
    carrier_id: int,
    vehicle_id: int,
    permit_type: str,
    user_id: int | None,
    result: dict,
) -> None:
    """Raise the in-app alert that carries a retry's outcome.

    The toast and failure modal only reach an operator who has the app open;
    this is the durable half, and the only half that works when the retry
    lands half an hour after they logged off.
    """
    if user_id is None:
        return
    try:
        from fleetmule_core.integrations.permits.registry import portal_display_name
        from fleetmule_core.models.driver import Vehicle
        from fleetmule_core.services.notification_service import (
            notify_permit_retry_result,
        )

        # A successful fetch returns an action/message payload with no
        # ``success`` key at all; only failures set it, and set it to False.
        succeeded = result.get("success") is not False
        failure = (
            result.get("failure") if isinstance(result.get("failure"), dict) else {}
        )
        headline = (failure or {}).get("portal_issue") or (failure or {}).get("title")

        async with get_async_db() as db:
            vehicle = await db.get(Vehicle, vehicle_id)
            await notify_permit_retry_result(
                db,
                user_id=user_id,
                client_id=carrier_id,
                vehicle_id=vehicle_id,
                permit_type=permit_type,
                portal_label=portal_display_name(permit_type),
                unit_number=vehicle.unit_number if vehicle else None,
                succeeded=succeeded,
                failure_headline=headline,
            )
            # notify_permit_retry_result only db.add()s + flush()es — it
            # relies on the caller to commit. get_async_db() never commits on
            # exit, so without this the notification row would be flushed
            # then discarded when the session closes and the operator would
            # never actually see it.
            await db.commit()
    except Exception as exc:  # noqa: BLE001 — notification must not fail the retry
        logger.warning(
            "permit_retry_notification_failed", vehicle_id=vehicle_id, error=str(exc)
        )
