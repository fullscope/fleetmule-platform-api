"""Listener that hands a driver's reply to fleetmule-core's appointment confirmations.

Once a driver has been reminded of an orientation or road test
(``appointment_confirmation_service.run_sweep``), their inbound messages on any
channel are read as the answer, until the row ends a day after the start. This
decides whether an inbound message is one of those, cheaply, and enqueues the
read — the model call and whatever the answer does run in
``workers/tasks/appointment_confirmations``.

The same guards, in the same cost order, as the winter-chain listener beside
it, and the driver is resolved by its ``resolve_driver_reply`` so the two
cannot disagree about who sent a message. The one difference is the open-row
check, which asks core whether a reminder is out. Each listener reads the
message as the answer to its own question; a driver with both open — an active
driver asked about chains and booked for a road test — is rare, and core
reads a message once per question.

Registered on MESSAGE_UPDATED as well as MESSAGE_CREATED for a driver who
answers by calling back: the call's transcript lands on an update. Other
updates — read receipts, status flips, a call summary being written — carry no
new answer and are dropped before any query, as the analysis listener drops
them. Core keeps the ledger: a message older than one already read is never
read, so a late transcript after the driver's next text is not either.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.appointment_confirmation_service import (
    has_open_confirmation,
)

from src.events.dispatcher import UcEventContext
from src.events.listeners.chains_outreach_reply import resolve_driver_reply
from src.events.types import UcEventType
from src.services.autopilot.message_body import render_message_body

logger = structlog.get_logger(__name__)

REPLY_KEY_TEMPLATE = "appointment_reply_enqueued:{message_id}"
REPLY_KEY_TTL_SECONDS = 900

#: Lets the ingest path finish writing the message before it is read.
TASK_COUNTDOWN_SECONDS = 5

REPLY_TASK_NAME = "src.workers.tasks.appointment_confirmations.process_driver_reply"


async def on_message_event_for_appointment_reply(
    payload: dict, ctx: UcEventContext
) -> None:
    message_id = payload.get("message_id")
    if not message_id:
        return
    if payload.get("message_type") not in (None, "incoming"):
        return
    if ctx.event_type == UcEventType.MESSAGE_UPDATED:
        content_attributes = payload.get("content_attributes")
        if not content_attributes:
            return
        if (content_attributes.get("data") or {}).get("summary"):
            return

    target = await _reminded_driver_for(ctx, message_id)
    if target is None:
        return
    client_id, driver_id = target

    key = REPLY_KEY_TEMPLATE.format(message_id=message_id)
    if not await ctx.redis.set(key, "1", nx=True, ex=REPLY_KEY_TTL_SECONDS):
        return

    # Inbound webhook flows rebuild the dispatcher with ``celery=None``.
    celery_app = ctx.celery
    if celery_app is None:
        from src.workers.celery_app import app as celery_app  # noqa: PLC0415

    celery_app.send_task(
        REPLY_TASK_NAME,
        args=[{"message_id": message_id}],
        countdown=TASK_COUNTDOWN_SECONDS,
    )
    logger.info(
        "appointment_reply_scheduled",
        message_id=message_id,
        client_id=client_id,
        driver_id=driver_id,
    )


async def _reminded_driver_for(
    ctx: UcEventContext, message_id: int
) -> tuple[int, int] | None:
    async with ctx.db_session_factory() as db:
        message = await UcMessage.find(db, message_id)
        if message is None or not render_message_body(message).strip():
            return None
        target = await resolve_driver_reply(db, message)
        if target is None:
            return None
        client_id, driver_id = target
        if not await has_open_confirmation(
            db, client_id=client_id, driver_id=driver_id
        ):
            return None
        return target
