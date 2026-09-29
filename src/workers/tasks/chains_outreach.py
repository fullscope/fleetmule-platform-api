"""Celery tasks for on-demand winter-chain outreach.

``send_outreach`` sends a batch the start route queued: one provider call per
driver outlasts any HTTP caller's timeout, so the route records the batch and
hands it here. ``process_driver_reply`` reads a driver's answer, enqueued by
``events/listeners/chains_outreach_reply`` once an inbound message is known to
come from a driver with an open question.

What gets sent, and what a reply means — tagging the unit on a clear yes — is
fleetmule-core's ``chains_outreach_service``; these only load and hand over.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.chains_outreach.send_outreach",
    bind=True,
    # One provider call per driver, up to the outreach cap.
    soft_time_limit=600,
    time_limit=720,
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def send_outreach(self, payload: dict) -> None:
    try:
        run_async(_send_outreach(payload))
    except Exception:
        if self.request.retries >= self.max_retries:
            # The last attempt: close what is still queued, so it neither reads
            # as "sending" for ever nor blocks asking again for a day.
            run_async(_abandon(payload))
        raise


async def _send_outreach(payload: dict) -> None:
    from fleetmule_core.services.chains_outreach_service import (
        OutreachUnavailable,
        abandon_queued_outreach,
        send_queued_outreach,
    )

    client_id = payload["client_id"]
    batch_id = payload["batch_id"]
    async with get_async_db() as db:
        try:
            # A retry sends only what is still queued, so nobody asked on an
            # earlier attempt is asked again.
            await send_queued_outreach(
                db,
                client_id=client_id,
                batch_id=batch_id,
                message=payload.get("message"),
            )
        except OutreachUnavailable:
            # This worker never registered a sender (UnifiedChat off here), and
            # retrying cannot change that. Close the batch rather than leave it
            # reading as "sending" for ever.
            closed = await abandon_queued_outreach(
                db, client_id=client_id, batch_id=batch_id
            )
            logger.error(
                "chains_outreach_send_unavailable",
                client_id=client_id,
                batch_id=batch_id,
                closed=closed,
            )


async def _abandon(payload: dict) -> None:
    from fleetmule_core.services.chains_outreach_service import (
        abandon_queued_outreach,
    )

    async with get_async_db() as db:
        closed = await abandon_queued_outreach(
            db, client_id=payload["client_id"], batch_id=payload["batch_id"]
        )
    logger.error(
        "chains_outreach_send_gave_up",
        client_id=payload["client_id"],
        batch_id=payload["batch_id"],
        closed=closed,
    )


@app.task(
    name="src.workers.tasks.chains_outreach.process_driver_reply",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_driver_reply(payload: dict) -> None:
    run_async(_process_driver_reply(payload))


async def _process_driver_reply(payload: dict) -> None:
    from fleetmule_core.models.uc_message import UcMessage
    from fleetmule_core.services.chains_outreach_service import record_driver_reply

    from src.events.listeners.chains_outreach_reply import resolve_driver_reply
    from src.services.autopilot.message_body import render_message_body

    message_id = payload.get("message_id")
    if not message_id:
        return

    async with get_async_db() as db:
        message = await UcMessage.find(db, message_id)
        if message is None:
            return
        target = await resolve_driver_reply(db, message)
        if target is None:
            return
        client_id, driver_id = target
        # The newly written part only — a quoted email thread would otherwise
        # hand the model our own question back as the driver's words.
        text = render_message_body(message)
        channel = message.channel_type
        outcome = await record_driver_reply(
            db,
            client_id=client_id,
            driver_id=driver_id,
            text=text,
            message_id=message_id,
            channel=channel,
        )

    logger.info(
        "chains_outreach_reply_task_done",
        message_id=message_id,
        client_id=client_id,
        status=outcome.status if outcome else None,
        auto_tagged=outcome.auto_tagged if outcome else 0,
    )
