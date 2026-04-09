import structlog
from fastapi import APIRouter, Depends
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.dependencies import get_uc_celery, get_uc_db
from src.unifiedchat.models.channels.telegram import ChannelTelegram

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("/{bot_token}")
async def receive_update(
    bot_token: str,
    payload: dict,
    db: AsyncSession = Depends(get_uc_db),
    celery=Depends(get_uc_celery),
):
    """Receive a Telegram Bot API webhook update."""
    result = await db.exec(
        select(ChannelTelegram).where(ChannelTelegram.bot_token == bot_token)
    )
    channel = result.first()
    if not channel:
        logger.warning("telegram_webhook_unknown_token")
        return {"ok": False}

    celery.send_task(
        "unifiedchat.process_telegram_event",
        args=[payload, channel.id],
    )
    logger.info(
        "telegram_webhook_received",
        channel_id=channel.id,
        has_message="message" in payload,
        has_edited="edited_message" in payload,
    )
    return {"ok": True}
