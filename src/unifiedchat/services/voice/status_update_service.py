import structlog
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.message import UcMessage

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

        # Find the voice_call message by source_id (call_sid)
        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == call_sid)
        )
        message = result.first()
        if not message:
            logger.warning("voice_status_message_not_found", call_sid=call_sid)
            return

        conversation = await UcConversation.find(self.db, message.conversation_id)
        if not conversation:
            logger.warning("voice_status_conversation_not_found", call_sid=call_sid)
            return

        # Update message content_attributes with call status
        msg_attrs = dict(message.content_attributes or {})
        data = dict(msg_attrs.get("data", {}))
        data["status"] = call_status

        if call_status == "in-progress":
            from datetime import UTC, datetime

            data["call_started_at"] = int(datetime.now(UTC).timestamp())
        elif call_status in ("completed", "no-answer", "failed"):
            from datetime import UTC, datetime

            now = int(datetime.now(UTC).timestamp())
            data["call_ended_at"] = now
            started = data.get("call_started_at")
            if started:
                data["call_duration"] = now - started

        msg_attrs["data"] = data
        message.content_attributes = msg_attrs
        await message.save(self.db)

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

        await self.dispatcher.dispatch(
            EventType.INBOX_UPDATED,
            {
                "account_id": conversation.account_id,
                "inbox_id": conversation.inbox_id,
                "event": EventType.INBOX_UPDATED.value,
            },
        )

        # Notify frontend about call status change
        await self.dispatcher.dispatch(
            EventType.CALL_STATUS_UPDATED,
            {
                "account_id": conversation.account_id,
                "conversation_id": conversation.id,
                "message_id": message.id,
                "event": EventType.CALL_STATUS_UPDATED.value,
                "call_status": call_status,
                "call_direction": data.get("call_direction", "inbound"),
                "call_sid": call_sid,
                "from": data.get("from"),
                "to": data.get("to"),
                "call_duration": data.get("call_duration"),
            },
        )
