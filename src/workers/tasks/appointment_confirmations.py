"""Celery tasks for orientation and road-test confirmations.

``sweep`` is the beat task: it sends the reminders that have come due and ends
the appointments that have passed. ``process_driver_reply`` reads a driver's
answer, enqueued by ``events/listeners/appointment_reply`` once an inbound
message is known to come from a driver with a reminder out.

What gets sent, and what a reply means — confirming, booking a new time,
moving a driver back to Lead — is fleetmule-core's
``appointment_confirmation_service``; these only load and hand over. The send
uses the driver sender ``driver_outreach_channel`` registers on each worker.
"""

from __future__ import annotations

from datetime import timedelta

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

#: The pass's own budget, inside the soft limit with room for the send already
#: in flight: core starts nothing new past it, so the limit never lands mid-send,
#: where it would be caught as a failed send and the email fallback tried. What
#: is left goes on the next beat, five minutes later; a pass is one of the
#: default queue's two slots, so it is kept short rather than sized to drain.
SWEEP_BUDGET = timedelta(seconds=150)


@app.task(
    name="src.workers.tasks.appointment_confirmations.sweep",
    soft_time_limit=240,
    time_limit=290,
)
def sweep() -> None:
    # No retry: the next beat picks up whatever this one did not, and a
    # reminder is claimed before it is sent, so nothing a half-finished pass
    # did is repeated.
    run_async(_sweep())


async def _sweep() -> None:
    from fleetmule_core.services.appointment_confirmation_service import run_sweep

    async with get_async_db() as db:
        # Core logs the pass, including reminders no registered sender could
        # send (``appointment_reminders_no_sender``).
        await run_sweep(db, budget=SWEEP_BUDGET)


@app.task(
    name="src.workers.tasks.appointment_confirmations.process_driver_reply",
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
    from fleetmule_core.services.appointment_confirmation_service import (
        record_driver_reply,
    )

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
        # hand the model our own reminder back as the driver's words.
        text = render_message_body(message)
        outcome = await record_driver_reply(
            db,
            client_id=client_id,
            driver_id=driver_id,
            text=text,
            message_id=message_id,
            message_at=message.created_at,
            channel=message.channel_type,
        )

    logger.info(
        "appointment_reply_task_done",
        message_id=message_id,
        client_id=client_id,
        status=outcome.status if outcome else None,
    )
