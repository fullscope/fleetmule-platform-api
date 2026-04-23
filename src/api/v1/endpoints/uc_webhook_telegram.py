import hmac

import structlog
from fastapi import APIRouter, Header, HTTPException, status

from src.settings import get_settings
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("")
async def receive_update(
    payload: dict,
    x_telegram_bot_api_secret_token: str | None = Header(None),
):
    """Receive a Telegram Bot API webhook update.

    Validates the ``X-Telegram-Bot-Api-Secret-Token`` header when
    ``settings.unifiedchat.telegram.webhook_secret`` is configured (set via
    ``setWebhook(secret_token=...)``).
    """
    settings = get_settings()

    _telegram_webhook_secret = settings.unifiedchat.telegram.webhook_secret
    expected_secret = (
        _telegram_webhook_secret.get_secret_value()
        if _telegram_webhook_secret is not None
        else ""
    )

    if expected_secret:
        if not hmac.compare_digest(
            x_telegram_bot_api_secret_token or "", expected_secret
        ):
            logger.warning(
                "telegram_webhook_auth_failed",
                has_token=x_telegram_bot_api_secret_token is not None,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid secret token",
            )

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
