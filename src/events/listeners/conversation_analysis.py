"""Listener that schedules combined AI analysis for a conversation.

Triggered by MESSAGE_CREATED and MESSAGE_UPDATED. The actual LLM work (a
single Gemini call that produces both a current-status summary and the list of
follow-up tasks, plus attachment downloads) is deferred to a Celery task so the
dispatcher's hot path stays cheap.

This replaces the two former listeners (``conversation_summary`` and
``conversation_task_creation``) — one trigger, one debounce, one task.

Two safeguards are stacked here:

1. **Eligibility gate.** We schedule only when the conversation has an
   *effective carrier* — either ``conversation.carrier_id`` is set, or its
   contact is linked to a driver (a driver always belongs to a carrier, so the
   worker can derive one). Without either, there is nothing to attach a task
   to and no driver to summarise, so the worker would just no-op — filter
   early and skip the round-trip. The gate also honours the conversation's
   ``ai_task_creation_enabled`` toggle: when task creation is off and the
   conversation is not driver-linked (so a summary would not be produced
   either), there is nothing left to do and we skip scheduling entirely.

2. **Redis debounce.** Operators frequently send bursts ("hi", "are you
   there?", "ok") within a few seconds. We coalesce those into a single run by
   setting ``conversation_analysis_pending:{conv_id}`` with ``NX`` + a TTL.
   When the SET succeeds we enqueue a Celery task with a countdown. While the
   key exists, additional events are no-ops; the already-scheduled task picks
   up every message that arrived since the last summary when it fires and
   deletes the key.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation

from src.events.dispatcher import UcEventContext

logger = structlog.get_logger(__name__)

DEBOUNCE_KEY_TEMPLATE = "conversation_analysis_pending:{conversation_id}"
DEBOUNCE_TTL_SECONDS = 45
TASK_COUNTDOWN_SECONDS = 35
ANALYSIS_TASK_NAME = "src.workers.tasks.uc_conversations.process_conversation_analysis"


async def on_message_event_for_analysis(payload: dict, ctx: UcEventContext) -> None:
    conversation_id = payload.get("conversation_id")
    message_id = payload.get("message_id")
    if not conversation_id or not message_id:
        return

    # Skip system-emitted activity markers (state transitions, etc.). Both
    # incoming (contact → carrier) and outgoing (operator → contact) messages
    # trigger analysis — an operator's reply can carry commitments that become
    # tasks, so it is analysed too.
    if payload.get("message_type") == "activity":
        return

    # MESSAGE_UPDATED fires for read receipts, status flips, transcript writes,
    # etc. Accept only content-bearing updates, and never re-fan a call-summary
    # write back into analysis.
    if ctx.event_type.value == "unifiedchat.message.updated":
        content_attributes = payload.get("content_attributes")
        if not content_attributes:
            return
        if (content_attributes.get("data") or {}).get("summary"):
            return

    # Eligibility gate: carrier set OR a linked driver (from which the worker
    # derives the carrier). Bail without scheduling otherwise.
    if not await _is_eligible(ctx, conversation_id):
        return

    debounce_key = DEBOUNCE_KEY_TEMPLATE.format(conversation_id=conversation_id)
    acquired = await ctx.redis.set(debounce_key, "1", nx=True, ex=DEBOUNCE_TTL_SECONDS)
    if not acquired:
        logger.debug(
            "conversation_analysis_debounced",
            conversation_id=conversation_id,
            message_id=message_id,
        )
        return

    # Inbound flows (email/SMS/Telegram webhooks → Celery task) rebuild the
    # dispatcher with ``celery=None``, so ``ctx.celery`` is missing for the very
    # events we most need to analyse. Fall back to the module-level Celery app —
    # tasks can safely enqueue other tasks.
    celery_app = ctx.celery
    if celery_app is None:
        from src.workers.celery_app import app as celery_app  # noqa: PLC0415

    celery_app.send_task(
        ANALYSIS_TASK_NAME,
        args=[
            {
                "conversation_id": conversation_id,
                "trigger_message_id": message_id,
            }
        ],
        countdown=TASK_COUNTDOWN_SECONDS,
    )
    logger.info(
        "conversation_analysis_scheduled",
        conversation_id=conversation_id,
        message_id=message_id,
        countdown=TASK_COUNTDOWN_SECONDS,
    )


async def _is_eligible(ctx: UcEventContext, conversation_id: int) -> bool:
    """Return True when scheduling the analysis pass can produce useful output.

    Baseline: the conversation must have an effective carrier — either
    ``carrier_id`` is set, or its contact is linked to a driver (the worker
    derives the carrier from the driver). Without either there is nothing to
    attach a task to and no driver to summarise.

    Task-creation toggle: when ``ai_task_creation_enabled`` is False, the pass
    no longer creates tasks, so its only remaining output is a driver summary.
    A non-driver conversation would then produce nothing — skip it to avoid
    spending LLM tokens. Driver-linked conversations still run for the summary
    (the suppressed task is enforced authoritatively in the analysis service).
    """
    async with ctx.db_session_factory() as db:
        conversation = await UcConversation.find(db, conversation_id)
        if not conversation:
            return False
        contact = await UcContact.find(db, conversation.contact_id)
        is_driver_linked = bool(contact and contact.driver_id is not None)
        has_effective_carrier = conversation.carrier_id is not None or is_driver_linked
        if not has_effective_carrier:
            return False
        if not conversation.ai_task_creation_enabled and not is_driver_linked:
            logger.debug(
                "conversation_analysis_skip_task_creation_disabled",
                conversation_id=conversation_id,
            )
            return False
        return True
