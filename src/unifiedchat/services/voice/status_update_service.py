import structlog
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.conversation import UcConversation

logger = structlog.get_logger(__name__)


class StatusUpdateService:
    """Handle Twilio voice call status webhook updates."""

    def __init__(self, db: AsyncSession, dispatcher: EventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict):
        call_sid = payload.get("CallSid", "")
        call_status = payload.get("CallStatus", "")

        if not call_sid:
            return

        result = await self.db.exec(
            select(UcConversation).where(
                UcConversation.identifier == call_sid,
            )
        )
        conversation = result.first()
        if not conversation:
            logger.warning("voice_status_conversation_not_found", call_sid=call_sid)
            return

        attrs = dict(conversation.additional_attributes)
        attrs["call_status"] = call_status

        if call_status == "in-progress":
            from datetime import UTC, datetime

            attrs["call_started_at"] = int(datetime.now(UTC).timestamp())
        elif call_status in ("completed", "no-answer", "failed"):
            from datetime import UTC, datetime

            now = int(datetime.now(UTC).timestamp())
            attrs["call_ended_at"] = now
            started = attrs.get("call_started_at")
            if started:
                attrs["call_duration"] = now - started

        conversation.additional_attributes = attrs
        await conversation.save(self.db)

        logger.info(
            "voice_status_updated",
            call_sid=call_sid,
            status=call_status,
        )

        await self.dispatcher.dispatch(
            EventType.CONVERSATION_UPDATED,
            {
                "account_id": conversation.account_id,
                "conversation_id": conversation.id,
                "event": EventType.CONVERSATION_UPDATED.value,
                "call_status": call_status,
            },
        )
