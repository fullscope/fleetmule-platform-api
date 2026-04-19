import structlog
from fastapi import APIRouter

from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("")
async def receive_update(
    payload: dict,
):
    """Receive a Telegram Bot API webhook update."""
    celery_app.send_task(
        "src.workers.tasks.uc_telegram.process_telegram_event",
        args=[payload],
    )
    logger.info(
        "telegram_webhook_received",
        has_message="message" in payload,
        has_edited="edited_message" in payload,
    )
    return {"ok": True}
