"""Persist conversation summaries onto a driver's activity timeline.

The DB/event-dispatch counterpart to ``summarise_conversation`` in
``summary.py``. Called by the Celery task fired by the
``conversation_summary`` listener after the debounce window elapses.

Flow:
1. Resolve UcMessage → UcConversation → UcContact. Skip when the contact
   is not linked to a driver (``contact.driver_id is None``).
2. Skip ``message_type=activity`` (these are system-emitted state
   markers, not real correspondence).
3. For voice-call messages skip until the transcript is ``ready`` — the
   listener will re-trigger on the subsequent MESSAGE_UPDATED that flips
   transcript status to ready.
4. Build a chronological transcript from the last N messages.
5. Pull the most recent prior ``CandidateActivity`` of type
   ``conversation_summary`` for this driver — that's the baseline the
   model compares against.
6. Call ``summarise_conversation``.
7. If the model marks it significant, append a new ``CandidateActivity``
   row; otherwise log and exit.
8. Track LLM token usage and emit a ``CONVERSATION_UPDATED`` event with
   ``summary_added=True`` so the frontend can invalidate the driver's
   activities query.
"""

from __future__ import annotations

from collections.abc import Sequence

import structlog
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel import desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.conversation.summary import (
    ConversationSummaryOutput,
    summarise_conversation,
)
from src.services.unifiedchat_service.usage_tracking import (
    track_conversation_summary_tokens,
)

logger = structlog.get_logger(__name__)


CONVERSATION_SUMMARY_ACTIVITY_TYPE = "conversation_summary"

# How many recent messages to feed the model. Driver/operator threads
# rarely exceed a few dozen; capping protects the prompt size on very
# long-running candidates.
MAX_MESSAGES_FOR_PROMPT = 80


class ConversationSummaryService:
    """Generate and persist an AI summary of a driver-linked conversation."""

    def __init__(self, db: AsyncSession, dispatcher: UcEventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        conversation_id = payload.get("conversation_id")
        trigger_message_id = payload.get("trigger_message_id") or payload.get(
            "message_id"
        )
        if not conversation_id:
            logger.info("conversation_summary_skip_missing_conversation")
            return

        conversation = await UcConversation.find(self.db, conversation_id)
        if not conversation:
            logger.info(
                "conversation_summary_no_conversation",
                conversation_id=conversation_id,
            )
            return

        contact = await UcContact.find(self.db, conversation.contact_id)
        if not contact or contact.driver_id is None:
            logger.info(
                "conversation_summary_skip_no_driver",
                conversation_id=conversation_id,
                contact_id=conversation.contact_id,
            )
            return

        driver = await Driver.find(self.db, contact.driver_id)
        if not driver:
            logger.info(
                "conversation_summary_skip_driver_missing",
                conversation_id=conversation_id,
                driver_id=contact.driver_id,
            )
            return

        messages = await self._load_messages(conversation_id)
        if not messages:
            logger.info(
                "conversation_summary_skip_no_messages",
                conversation_id=conversation_id,
            )
            return

        trigger_message = self._resolve_trigger(messages, trigger_message_id)
        if not self._trigger_is_summarisable(trigger_message):
            logger.info(
                "conversation_summary_skip_trigger_not_ready",
                conversation_id=conversation_id,
                trigger_message_id=trigger_message_id,
                content_type=getattr(trigger_message, "content_type", None),
                message_type=getattr(trigger_message, "message_type", None),
            )
            return

        transcript = self._build_transcript(messages, contact, driver)
        prior_summary = await self._latest_prior_summary(driver.id)

        try:
            output, usage = await summarise_conversation(
                prior_summary=prior_summary,
                transcript=transcript,
            )
        except Exception:
            logger.exception(
                "conversation_summary_generation_failed",
                conversation_id=conversation_id,
                driver_id=driver.id,
            )
            raise

        if not output.is_significant:
            logger.info(
                "conversation_summary_not_significant",
                conversation_id=conversation_id,
                driver_id=driver.id,
                reason=output.reason_skipped,
            )
            # Still record the tokens — we paid for them.
            await self._track_usage(conversation, trigger_message, driver, usage)
            return

        activity = await self._record_activity(
            driver=driver,
            conversation=conversation,
            trigger_message=trigger_message,
            output=output,
        )
        await self._track_usage(conversation, trigger_message, driver, usage)
        await self._dispatch_summary_added(conversation, driver, activity)

        logger.info(
            "conversation_summary_attached",
            conversation_id=conversation_id,
            driver_id=driver.id,
            activity_id=activity.id,
            topic_count=len(output.topics),
        )

    async def _load_messages(self, conversation_id: int) -> list[UcMessage]:
        """Fetch the last ``MAX_MESSAGES_FOR_PROMPT`` messages, oldest first."""
        result = await self.db.exec(
            select(UcMessage)
            .where(UcMessage.conversation_id == conversation_id)
            .order_by(desc(UcMessage.created_at), desc(UcMessage.id))
            .limit(MAX_MESSAGES_FOR_PROMPT)
        )
        newest_first = list(result.all())
        return list(reversed(newest_first))

    def _resolve_trigger(
        self, messages: Sequence[UcMessage], trigger_message_id: int | None
    ) -> UcMessage:
        """Pick the message that fired the listener (or the newest fallback)."""
        if trigger_message_id is not None:
            for m in messages:
                if m.id == trigger_message_id:
                    return m
        # Either the trigger id was not provided or the message rolled out
        # of the recent window. Use the newest message as a stand-in — its
        # significance still anchors the model's decision.
        return messages[-1]

    def _trigger_is_summarisable(self, message: UcMessage) -> bool:
        """Return False when the triggering message is not real content."""
        if message.message_type == "activity":
            return False
        if message.content_type == "voice_call":
            data = (message.content_attributes or {}).get("data") or {}
            transcript = data.get("transcript") or {}
            if transcript.get("status") != "ready":
                return False
            if not (transcript.get("dialogue") or "").strip():
                return False
        return True

    async def _latest_prior_summary(self, driver_id: int) -> str | None:
        result = await self.db.exec(
            select(CandidateActivity)
            .where(CandidateActivity.driver_id == driver_id)
            .where(CandidateActivity.type == CONVERSATION_SUMMARY_ACTIVITY_TYPE)
            .order_by(desc(CandidateActivity.created_at), desc(CandidateActivity.id))
            .limit(1)
        )
        prior = result.first()
        return prior.description if prior else None

    def _build_transcript(
        self,
        messages: Sequence[UcMessage],
        contact: UcContact,
        driver: Driver,
    ) -> str:
        lines: list[str] = []
        driver_name = (
            f"{driver.first_name} {driver.last_name}".strip()
            or contact.name
            or "driver"
        )
        for m in messages:
            content = self._extract_content(m).strip()
            if not content:
                continue
            channel = m.channel_type or "unknown"
            direction = m.message_type or "unknown"
            sender = self._sender_label(m, driver_name)
            ts = m.created_at.isoformat() if m.created_at else "?"
            lines.append(f"[{channel}] [{direction}] [{ts}] {sender}: {content}")
        return "\n".join(lines)

    def _extract_content(self, m: UcMessage) -> str:
        if m.content_type == "voice_call":
            data = (m.content_attributes or {}).get("data") or {}
            transcript = data.get("transcript") or {}
            dialogue = (transcript.get("dialogue") or "").strip()
            if not dialogue:
                return ""
            return f"(call transcript)\n{dialogue}"
        return m.content or ""

    def _sender_label(self, m: UcMessage, driver_name: str) -> str:
        if m.message_type == "incoming":
            return driver_name
        if m.message_type == "outgoing":
            return m.sender_name or "operator"
        return m.sender_name or m.message_type or "system"

    async def _record_activity(
        self,
        *,
        driver: Driver,
        conversation: UcConversation,
        trigger_message: UcMessage,
        output: ConversationSummaryOutput,
    ) -> CandidateActivity:
        activity = CandidateActivity(
            driver_id=driver.id,
            type=CONVERSATION_SUMMARY_ACTIVITY_TYPE,
            description=output.summary or "",
            metadata_={
                "conversation_id": conversation.id,
                "message_id": trigger_message.id,
                "channel_type": trigger_message.channel_type,
                "topics": list(output.topics),
                "model_spec": "google:gemini-2.5-flash",
            },
            actor_id=None,
        )
        await activity.save(self.db)
        return activity

    async def _track_usage(
        self,
        conversation: UcConversation,
        trigger_message: UcMessage,
        driver: Driver,
        usage: dict,
    ) -> None:
        try:
            await track_conversation_summary_tokens(
                self.db,
                carrier_id=conversation.carrier_id,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                model_spec=usage["model_spec"],
                inbox_id=conversation.inbox_id,
                conversation_id=conversation.id,
                driver_id=driver.id,
                message_id=trigger_message.id,
            )
        except Exception:
            logger.warning(
                "conversation_summary_usage_track_failed",
                conversation_id=conversation.id,
                exc_info=True,
            )

    async def _dispatch_summary_added(
        self,
        conversation: UcConversation,
        driver: Driver,
        activity: CandidateActivity,
    ) -> None:
        await self.dispatcher.dispatch(
            UcEventType.CONVERSATION_UPDATED,
            {
                "carrier_id": conversation.carrier_id,
                "conversation_id": conversation.id,
                "driver_id": driver.id,
                "activity_id": activity.id,
                "summary_added": True,
                "event": UcEventType.CONVERSATION_UPDATED.value,
            },
        )
