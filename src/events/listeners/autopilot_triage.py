"""Listener that schedules autopilot triage for a newly-arrived message.

Deliberately *not* debounced, unlike the conversation-analysis listener next
door. That one summarises a conversation, so coalescing a burst of three
messages into one run is strictly better. This one classifies a message, and a
burst of three messages can easily be three different things — a claim notice,
its attachment cover note, and an unrelated question. Skipping two of them to
save a model call would skip the deadline.

What it does instead is guard hard on the hot path, so the cost stays
proportionate:

* Incoming messages only. Outgoing replies are the operator's own words and are
  already read by the conversation-analysis pass.
* Content-bearing messages only. A read receipt or a bare status flip has
  nothing to classify.
* A carrier must be resolvable. The platform (NULL-carrier) inbox has no rules,
  no claims and no notification audience.
* A per-message Redis key makes the enqueue idempotent, so a redelivered event
  cannot cause a second classification (and a second usage record) for the same
  message.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage

from src.events.dispatcher import UcEventContext

logger = structlog.get_logger(__name__)

#: Idempotency key, not a debounce: it prevents the *same* message being
#: enqueued twice, and never prevents a *different* message being enqueued.
TRIAGE_KEY_TEMPLATE = "autopilot_triage_enqueued:{message_id}"
TRIAGE_KEY_TTL_SECONDS = 900

#: A short delay so the message's attachments and provider metadata have
#: finished being written by the ingest path that created it.
TASK_COUNTDOWN_SECONDS = 10

TRIAGE_TASK_NAME = "src.workers.tasks.autopilot.process_message_triage"


async def on_message_created_for_triage(payload: dict, ctx: UcEventContext) -> None:
    message_id = payload.get("message_id")
    conversation_id = payload.get("conversation_id")
    if not message_id or not conversation_id:
        return

    if payload.get("message_type") != "incoming":
        return

    if not await _is_eligible(ctx, message_id):
        return

    key = TRIAGE_KEY_TEMPLATE.format(message_id=message_id)
    acquired = await ctx.redis.set(key, "1", nx=True, ex=TRIAGE_KEY_TTL_SECONDS)
    if not acquired:
        logger.debug("autopilot_triage_already_enqueued", message_id=message_id)
        return

    # Inbound webhook flows rebuild the dispatcher with ``celery=None``, so fall
    # back to the module-level app — the same pattern the analysis listener uses.
    celery_app = ctx.celery
    if celery_app is None:
        from src.workers.celery_app import app as celery_app  # noqa: PLC0415

    celery_app.send_task(
        TRIAGE_TASK_NAME,
        args=[{"message_id": message_id, "conversation_id": conversation_id}],
        countdown=TASK_COUNTDOWN_SECONDS,
    )
    logger.info(
        "autopilot_triage_scheduled",
        message_id=message_id,
        conversation_id=conversation_id,
    )


async def _is_eligible(ctx: UcEventContext, message_id: int) -> bool:
    """Cheap pre-flight so we never enqueue a run that would immediately no-op."""
    async with ctx.db_session_factory() as db:
        message = await UcMessage.find(db, message_id)
        if message is None or message.message_type != "incoming":
            return False

        has_content = bool((message.content or "").strip())
        attrs = message.content_attributes or {}
        has_files = bool(attrs.get("attachments") or attrs.get("telegram_file_id"))
        has_transcript = message.content_type == "voice_call"
        if not (has_content or has_files or has_transcript):
            return False

        carrier_id = message.carrier_id
        if carrier_id is None:
            conversation = await UcConversation.find(db, message.conversation_id)
            carrier_id = conversation.carrier_id if conversation else None
        return carrier_id is not None
