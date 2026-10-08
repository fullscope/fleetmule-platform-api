"""Listener that hands a driver's reply to fleetmule-core's chain outreach.

When a driver was asked whether their truck has winter chains
(``chains_outreach_service.start_outreach``), their next inbound message on any
channel is read as the answer. This decides whether an inbound message is one
of those, cheaply, and enqueues the read — the model call and the tagging run
in ``workers/tasks/chains_outreach``.

Guards, in cost order:

* an incoming message, per the payload when it says, then per the row;
* text to read, by the same renderer the task hands core — so a call still
  ringing is not enqueued yet, and does not spend the key below;
* a contact linked to a driver, and a carrier to scope them to — the reply is
  matched by driver, and the question was sent linked to one;
* that driver has an open question inside the reply window — one indexed
  query, so a driver nobody asked costs no task and no model call;
* a per-message Redis key, so two events for one message enqueue one read.
  Core also recognises a message it already read, which is what holds across
  a key expiring.

Registered on MESSAGE_UPDATED as well as MESSAGE_CREATED because a driver may
answer by calling back: a call is stored while it rings, with no text, and its
transcript arrives on a later update. The text guard is what makes listening to
updates cheap — a read receipt on an answered message finds no open question.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.chains_outreach_service import has_open_outreach
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventContext
from src.services.autopilot.message_body import render_message_body

logger = structlog.get_logger(__name__)

REPLY_KEY_TEMPLATE = "chains_outreach_reply_enqueued:{message_id}"
REPLY_KEY_TTL_SECONDS = 900

#: Lets the ingest path finish writing the message before it is read.
TASK_COUNTDOWN_SECONDS = 5

REPLY_TASK_NAME = "src.workers.tasks.chains_outreach.process_driver_reply"


async def on_message_event_for_chains_reply(payload: dict, ctx: UcEventContext) -> None:
    message_id = payload.get("message_id")
    if not message_id:
        return
    if payload.get("message_type") not in (None, "incoming"):
        return

    target = await _open_question_for(ctx, message_id)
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
        "chains_outreach_reply_scheduled",
        message_id=message_id,
        client_id=client_id,
        driver_id=driver_id,
    )


async def resolve_driver_reply(
    db: AsyncSession, message: UcMessage
) -> tuple[int, int] | None:
    """``(client_id, driver_id)`` an incoming message could answer for, or None.

    Shared with the task, so the pre-flight and the read agree on who sent it.
    """
    if message.message_type != "incoming" or message.contact_id is None:
        return None
    contact = await UcContact.find(db, message.contact_id)
    if contact is None or contact.driver_id is None:
        return None
    client_id = message.carrier_id
    if client_id is None:
        conversation = await UcConversation.find(db, message.conversation_id)
        client_id = conversation.carrier_id if conversation else None
    if client_id is None:
        client_id = contact.carrier_id
    if client_id is None:
        return None
    return client_id, contact.driver_id


async def _open_question_for(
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
        if not await has_open_outreach(db, client_id=client_id, driver_id=driver_id):
            return None
        return target
