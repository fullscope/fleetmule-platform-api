"""Listener that schedules conversation summarisation for driver-linked chats.

Triggered by MESSAGE_CREATED and MESSAGE_UPDATED. The actual LLM work is
deferred to a Celery task so the dispatcher's hot path stays cheap.

Two safeguards are stacked here:

1. **Driver gate.** We only schedule when the conversation's contact has
   a non-null ``driver_id``. Without a driver there is nowhere to attach
   the resulting Activity row, so the task would just no-op anyway —
   filter early and skip the worker round-trip.

2. **Redis debounce.** Operators frequently send bursts ("hi", "are you
   there?", "ok") within a few seconds. We coalesce those into a single
   summary run by setting ``conversation_summary_pending:{conv_id}`` with
   ``NX`` + a 30 s TTL. When the SET succeeds we enqueue a Celery task
   with ``countdown=20``. While the key exists, additional events are
   no-ops; the already-scheduled task will pick up everything in the
   conversation when it eventually fires and deletes the key.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation

from src.events.dispatcher import UcEventContext

logger = structlog.get_logger(__name__)

DEBOUNCE_KEY_TEMPLATE = "conversation_summary_pending:{conversation_id}"
DEBOUNCE_TTL_SECONDS = 30
TASK_COUNTDOWN_SECONDS = 20
SUMMARIZE_TASK_NAME = "src.workers.tasks.uc_conversations.process_conversation_summary"


async def on_message_event_for_summary(payload: dict, ctx: UcEventContext) -> None:
    conversation_id = payload.get("conversation_id")
    message_id = payload.get("message_id")
    if not conversation_id or not message_id:
        return

    # Skip system-emitted activity markers (state transitions, etc.).
    if payload.get("message_type") == "activity":
        return

    # MESSAGE_UPDATED fires for read receipts, status changes, transcript
    # writes, call status fan-outs, and more. Without a structural way to
    # tell them apart, accept the update only when it carries content
    # attributes (transcript becoming ready, summary blob filled in) or
    # when it's clearly a content-bearing event (e.g. voice_call status
    # transitioning to completed with a transcript). Plain status flips
    # (delivered → read) ship without content_attributes — skip those.
    if ctx.event_type.value == "unifiedchat.message.updated":
        content_attributes = payload.get("content_attributes")
        if not content_attributes:
            return
        # Call-summary writes land in content_attributes["data"]["summary"]
        # and re-dispatch MESSAGE_UPDATED. The user triggered the call
        # summary explicitly — don't fan that out into a conversation
        # re-summary.
        if (content_attributes.get("data") or {}).get("summary"):
            return

    # Driver-link gate. Bail without scheduling when the conversation has
    # no linked driver — no point spinning up a worker to discover the
    # same thing.
    if not await _has_linked_driver(ctx, conversation_id):
        return

    debounce_key = DEBOUNCE_KEY_TEMPLATE.format(conversation_id=conversation_id)
    acquired = await ctx.redis.set(debounce_key, "1", nx=True, ex=DEBOUNCE_TTL_SECONDS)
    if not acquired:
        logger.debug(
            "conversation_summary_debounced",
            conversation_id=conversation_id,
            message_id=message_id,
        )
        return

    # Inbound flows (email/SMS/Telegram webhooks → Celery task) rebuild
    # the dispatcher with ``celery=None``, so ``ctx.celery`` is missing
    # for the very events we most need to summarise. Fall back to the
    # module-level Celery app — tasks can safely enqueue other tasks.
    celery_app = ctx.celery
    if celery_app is None:
        from src.workers.celery_app import app as celery_app  # noqa: PLC0415

    celery_app.send_task(
        SUMMARIZE_TASK_NAME,
        args=[
            {
                "conversation_id": conversation_id,
                "trigger_message_id": message_id,
            }
        ],
        countdown=TASK_COUNTDOWN_SECONDS,
    )
    logger.info(
        "conversation_summary_scheduled",
        conversation_id=conversation_id,
        message_id=message_id,
        countdown=TASK_COUNTDOWN_SECONDS,
    )


async def _has_linked_driver(ctx: UcEventContext, conversation_id: int) -> bool:
    """Return True when the conversation's contact has a driver_id."""
    async with ctx.db_session_factory() as db:
        conversation = await UcConversation.find(db, conversation_id)
        if not conversation:
            return False
        contact = await UcContact.find(db, conversation.contact_id)
        return bool(contact and contact.driver_id is not None)
