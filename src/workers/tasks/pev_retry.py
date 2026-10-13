"""Celery task: process PEV retries for pending verification requests."""

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(
    name="src.workers.tasks.pev_retry.process_pev_retries",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_pev_retries():
    """Poll for PEV requests due for retry or scheduled follow-up emails."""
    run_async(_process_pev_retries())


async def _process_pev_retries():
    from fleetmule_core.services.pev_service import pev_service

    async with get_async_db() as db:
        retry_count = await pev_service.process_retries(db)
        scheduled_count = await pev_service.process_scheduled_sends(db)
        if retry_count or scheduled_count:
            logger.info(
                "pev_followups_processed",
                retry_count=retry_count,
                scheduled_count=scheduled_count,
            )


@app.task(
    name="src.workers.tasks.pev_retry.send_new_pev_requests",
    soft_time_limit=300,
    time_limit=360,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def send_new_pev_requests(pev_request_ids: list[int], client_id: int):
    """Email previous employers the first PEV request opened elsewhere.

    fleetmule-core queues this by name (``workers.dispatch.enqueue_pev_sends``)
    for the driver portal's apply, which opens the requests in
    ``fleetmule-driver-api`` but must not send them there: each send renders
    a PDF, uploads it and calls the email provider, and its signing link and
    reply address come from this app's settings (B5-12).
    """
    run_async(_send_new_pev_requests(pev_request_ids, client_id))


async def _send_new_pev_requests(pev_request_ids: list[int], client_id: int) -> int:
    """Send each request still waiting for its first email; return how many.

    Delivery is at least once and a retry re-runs the whole list, so a request
    is sent only while it is ``pending`` with no successful attempt, and only
    under a row lock: a second delivery running alongside skips the row, and
    one running after finds it ``sent``. A request on another carrier, or for a
    person archived or terminated since applying, is left alone.
    """
    from fleetmule_core.models.driver import Driver, DriverStatus
    from fleetmule_core.models.pev import (
        PevAttempt,
        PevAttemptMethod,
        PevRequest,
        PevRequestStatus,
    )
    from fleetmule_core.services.pev_service import pev_service
    from sqlmodel import select

    sent = 0
    async with get_async_db() as db:
        for pev_request_id in pev_request_ids:
            pev_request = (
                await db.exec(
                    select(PevRequest)
                    .where(
                        PevRequest.id == pev_request_id,
                        PevRequest.client_id == client_id,
                    )
                    .with_for_update(skip_locked=True)
                )
            ).first()
            if pev_request is None:
                continue
            delivered = (
                await db.exec(
                    select(PevAttempt.id).where(
                        PevAttempt.pev_request_id == pev_request.id,
                        PevAttempt.success.is_(True),
                    )
                )
            ).first()
            driver = await Driver.find(db, pev_request.driver_id)
            if (
                pev_request.status != PevRequestStatus.pending
                or not pev_request.employer_email
                or delivered is not None
                or driver is None
                or driver.status in (DriverStatus.archived, DriverStatus.terminated)
            ):
                # Nothing was written; ending the transaction frees the lock.
                await db.commit()
                logger.info(
                    "pev_first_send_skipped",
                    pev_request_id=pev_request_id,
                    status=getattr(pev_request.status, "value", pev_request.status),
                    has_email=bool(pev_request.employer_email),
                    already_delivered=delivered is not None,
                )
                continue
            # ``auto`` is what starts the reminder cycle (``next_retry_at``),
            # the same as the carrier-hosted submit's own first send.
            attempt = await pev_service.send_pev_email(
                db=db, pev_request=pev_request, method=PevAttemptMethod.auto
            )
            if attempt is not None and attempt.success:
                sent += 1
    logger.info(
        "pev_first_sends_processed",
        client_id=client_id,
        requested=len(pev_request_ids),
        sent=sent,
    )
    return sent
