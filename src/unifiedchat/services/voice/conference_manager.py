import structlog
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.models.conversation import UcConversation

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
            result = await self.db.exec(
                select(UcConversation).where(
                    UcConversation.additional_attributes["conference_sid"].as_string()
                    == conference_sid,
                )
            )
            conversation = result.first()
            if conversation:
                attrs = dict(conversation.additional_attributes)
                attrs["conference_ended"] = True
                conversation.additional_attributes = attrs
                await conversation.save(self.db)
