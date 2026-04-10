import structlog
from fastapi import APIRouter, Depends

from src.unifiedchat.dependencies import get_uc_celery

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("")
async def receive_update(
    payload: dict,
    celery=Depends(get_uc_celery),
):
    """Receive a Telegram Bot API webhook update."""
    celery.send_task(
        "unifiedchat.process_telegram_event",
        args=[payload],
    )
    logger.info(
        "telegram_webhook_received",
        has_message="message" in payload,
        has_edited="edited_message" in payload,
    )
    return {"ok": True}
