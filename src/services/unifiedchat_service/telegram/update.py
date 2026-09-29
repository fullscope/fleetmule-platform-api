import structlog
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.telegram.rich_message import (
    rich_message_to_text,
)

logger = structlog.get_logger(__name__)


class TelegramUpdateMessageService:
    """Handle edited Telegram messages."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def process(self, edited_message: dict):
        message_id = str(edited_message.get("message_id", ""))
        new_text = edited_message.get("text") or rich_message_to_text(
            edited_message.get("rich_message")
        )

        if not message_id or not new_text:
            return

        result = await self.db.exec(
            select(UcMessage).where(UcMessage.source_id == message_id)
        )
        message = result.first()
        if not message:
            logger.info("telegram_edit_message_not_found", source_id=message_id)
            return

        message.content = new_text
        await message.save(self.db)
        logger.info("telegram_message_updated", message_id=message.id)
