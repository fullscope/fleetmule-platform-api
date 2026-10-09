import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from sqlalchemy import func
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.telegram.rich_message import (
    rich_message_to_text,
)

logger = structlog.get_logger(__name__)


def select_chat_messages(source_id: str, chat_id: str):
    """Select the stored Telegram messages with ``source_id`` in ``chat_id``.

    A Telegram message_id is unique only within its chat — every chat counts
    from 1 — so a message is matched on the chat as well, or it lands on
    whichever conversation holds the same number. The chat a conversation
    belongs to is the one ``SendTelegramService`` sends to: its
    ``telegram_chat_id`` attribute, else its contact's telegram_id.
    """
    conversation_chat_id = func.coalesce(
        func.nullif(
            UcConversation.additional_attributes["telegram_chat_id"].as_string(),
            "",
        ),
        UcContact.telegram_id,
    )
    return (
        select(UcMessage)
        .join(UcConversation, UcConversation.id == UcMessage.conversation_id)
        .outerjoin(UcContact, UcContact.id == UcConversation.contact_id)
        .where(
            UcMessage.source_id == source_id,
            UcMessage.channel_type == ChannelType.telegram,
            conversation_chat_id == chat_id,
        )
    )


class TelegramUpdateMessageService:
    """Handle edited Telegram messages."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def process(self, edited_message: dict):
        message_id = str(edited_message.get("message_id", ""))
        chat_id = str((edited_message.get("chat") or {}).get("id", ""))
        new_text = edited_message.get("text") or rich_message_to_text(
            edited_message.get("rich_message")
        )

        if not message_id or not chat_id or not new_text:
            return

        result = await self.db.exec(select_chat_messages(message_id, chat_id))
        # More than one row is the same Telegram message recorded twice (a
        # redelivered webhook), so each copy takes the edit.
        messages = result.all()
        if not messages:
            logger.info(
                "telegram_edit_message_not_found",
                source_id=message_id,
                chat_id=chat_id,
            )
            return

        for message in messages:
            message.content = new_text
            await message.save(self.db)
            logger.info("telegram_message_updated", message_id=message.id)
