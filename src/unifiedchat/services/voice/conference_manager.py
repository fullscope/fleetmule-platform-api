import structlog
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.message import UcMessage

logger = structlog.get_logger(__name__)


class ConferenceManager:
    """Handle Twilio conference lifecycle events."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def handle_event(self, payload: dict):
        conference_sid = payload.get("ConferenceSid", "")
        event = payload.get("StatusCallbackEvent", "")

        logger.info(
            "conference_event",
            conference_sid=conference_sid,
            event=event,
        )

        if event == "conference-end":
            # Find the voice_call message that has this conference_sid
            result = await self.db.exec(
                select(UcMessage).where(
                    UcMessage.content_attributes["data"]["conference_sid"].as_string()
                    == conference_sid,
                )
            )
            message = result.first()
            if message:
                msg_attrs = dict(message.content_attributes or {})
                data = dict(msg_attrs.get("data", {}))
                data["conference_ended"] = True
                msg_attrs["data"] = data
                message.content_attributes = msg_attrs
                await message.save(self.db)
