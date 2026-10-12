"""Listener that schedules autopilot triage for an inbound message.

Deliberately *not* debounced, unlike the conversation-analysis listener next
door. That one summarises a conversation, so coalescing a burst of three
messages into one run is strictly better. This one classifies a message, and a
burst of three messages can easily be three different things — a claim notice,
its attachment cover note, and an unrelated question. Skipping two of them to
save a model call would skip the deadline.

It runs on MESSAGE_CREATED *and* MESSAGE_UPDATED, because on one channel the
message that arrives is not yet the message that can be read. A phone call is
persisted the moment it rings, carrying nothing but "Incoming call from
+1555…"; its transcript is written minutes later by the transcription pipeline,
which dispatches MESSAGE_UPDATED. Listening only to creation meant every call
was classified while it was still ringing — on an empty body, which
short-circuits to ``unclassified`` — and never looked at again, so an adjuster
phoning in about a claim reached nothing.

What it does instead of a debounce is guard hard on the hot path, so the cost
stays proportionate:

* The platform switch is on. ``APP_AUTOPILOT_ENABLED`` defaults False, and off
  means Molly does not read the inbox at all — checked here, before the DB
  round-trip, because reading is a metered model call per inbound message.
* Incoming messages only. Outgoing replies are the operator's own words and are
  already read by the conversation-analysis pass.
* Not from a sender the carrier has blocked. Their mail is normally filed in
  the archive without a MESSAGE_CREATED at all, but a reply on a thread that
  was already live is published so the person working it sees it arrive, and
  carries ``sender_filtered`` instead. The payload flag rather than the
  conversation's ``ai_task_creation_enabled``: that switch belongs to the
  analysis pass, and switching a thread's tasks off has never stopped triage.
* Readable messages only, judged by the same per-channel reader the classifier
  is fed (``autopilot.message_body``). A call that is still ringing, a read
  receipt, a bare status flip — nothing to classify, no run scheduled.
* Messages nobody has read yet. A message with a real classification on file has
  had its one triage; re-running would append a second claim-timeline entry and
  count a second occurrence against the ladder for one piece of correspondence.
  An ``unclassified`` verdict is not "read" — that is the marker for a message
  whose body could not be made sense of, and if a later update gives it one
  (the transcript landing on a call already triaged by an older deploy), it
  deserves the second look.
* A carrier must be resolvable. The platform (NULL-carrier) inbox has no rules,
  no claims and no notification audience.
* That carrier is in the pilot and has switched autopilot on. Both are asked
  through ``autopilot.pilot``, in the same call ``triage_service`` makes, so
  the pre-flight and the authority cannot drift. Checked here rather than
  earlier because they need the carrier id the bullet above resolves; the
  allowlist is an in-memory set and goes first, so only a carrier already in
  the pilot pays for the config read behind it.
* A per-message Redis key makes the enqueue idempotent, so two updates landing
  together cannot cause two classifications for the same message.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.autopilot import MessageCategory, MessageClassification
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel import select

from src.events.dispatcher import UcEventContext
from src.services.autopilot import pilot
from src.services.autopilot.message_body import has_readable_content
from src.settings import settings

logger = structlog.get_logger(__name__)

#: Idempotency key, not a debounce: it prevents the *same* message being
#: enqueued twice, and never prevents a *different* message being enqueued.
TRIAGE_KEY_TEMPLATE = "autopilot_triage_enqueued:{message_id}"
TRIAGE_KEY_TTL_SECONDS = 900

#: A short delay so the message's attachments and provider metadata have
#: finished being written by the ingest path that created it.
TASK_COUNTDOWN_SECONDS = 10

TRIAGE_TASK_NAME = "src.workers.tasks.autopilot.process_message_triage"


async def on_message_event_for_triage(payload: dict, ctx: UcEventContext) -> None:
    if not settings.AUTOPILOT_ENABLED:
        return

    message_id = payload.get("message_id")
    conversation_id = payload.get("conversation_id")
    if not message_id or not conversation_id:
        return

    # MESSAGE_UPDATED payloads do not all carry message_type; when they do, use
    # it as the free early exit. The DB check below is the authority either way.
    if payload.get("message_type") not in (None, "incoming"):
        return

    if payload.get("sender_filtered"):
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
        # Not ``event``: that key is structlog's own.
        trigger=getattr(ctx.event_type, "value", None),
    )


async def _is_eligible(ctx: UcEventContext, message_id: int) -> bool:
    """Cheap pre-flight so we never enqueue a run that would immediately no-op."""
    async with ctx.db_session_factory() as db:
        message = await UcMessage.find(db, message_id)
        if message is None or message.message_type != "incoming":
            return False

        if not has_readable_content(message):
            return False

        if await _already_read(db, message_id):
            return False

        carrier_id = message.carrier_id
        if carrier_id is None:
            conversation = await UcConversation.find(db, message.conversation_id)
            carrier_id = conversation.carrier_id if conversation else None
        if carrier_id is None:
            return False

        # The same call ``triage_service`` makes, so the two cannot drift into
        # two answers. It asks the free gates first — the allowlist is an
        # in-memory set — and costs one indexed SELECT only for a carrier
        # already in the pilot. Worth it: without it an allowlisted carrier that
        # has not switched autopilot on yet gets a Celery task and an INFO line
        # for every inbound message, for as long as that state lasts — and the
        # task would do nothing but log.
        #
        # ``triage_service`` re-checks regardless; it is the authority and this
        # is the pre-flight.
        skip, _policy = await pilot.resolve_for_read(db, carrier_id)
        return skip is None


async def _already_read(db, message_id: int) -> bool:
    """Has this message already been classified into a real category?

    The Redis key alone cannot carry this: the triage task releases it when a
    run fails, and it expires on its own, so a message updated a second time an
    hour later would otherwise be triaged twice — two claim-timeline entries and
    two ladder occurrences for one piece of correspondence.
    """
    result = await db.exec(
        select(MessageClassification.category).where(
            MessageClassification.message_id == message_id
        )
    )
    category = result.first()
    # ``!=`` rather than ``is not``: ``MessageCategory`` is a ``StrEnum``, so
    # this holds whether the driver hands back the member or its raw value.
    return category is not None and category != MessageCategory.unclassified
