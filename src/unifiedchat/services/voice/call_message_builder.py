from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.models.message import ContentType


class CallMessageBuilder:
    """Build voice call messages with proper metadata."""

    def __init__(
        self,
        db: AsyncSession,
        account_id: int,
        conversation_id: int,
        inbox_id: int,
    ):
        self.builder = MessageBuilder(
            db=db,
            account_id=account_id,
            conversation_id=conversation_id,
            inbox_id=inbox_id,
        )

    async def create_call_message(
        self,
        call_sid: str,
        status: str,
        from_number: str,
        to_number: str,
        contact_id: int | None = None,
        sender_id: int | None = None,
    ):
        return await self.builder.create(
            content="Voice Call",
            content_type=ContentType.voice_call,
            source_id=call_sid,
            contact_id=contact_id,
            sender_id=sender_id,
            content_attributes={
                "data": {
                    "call_sid": call_sid,
                    "status": status,
                    "from": from_number,
                    "to": to_number,
                }
            },
        )
