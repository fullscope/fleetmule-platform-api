import structlog
from fastapi import APIRouter, Header, HTTPException, Request, status

from src.api.v1.endpoints.auth import limiter
from src.settings import get_settings
from src.utils.secret_compare import secrets_equal
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post("")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT_TELEGRAM)
async def receive_update(
    request: Request,
    payload: dict,
    x_telegram_bot_api_secret_token: str | None = Header(None),
):
    """Receive a Telegram Bot API webhook update.

    Validates the ``X-Telegram-Bot-Api-Secret-Token`` header when
    ``settings.unifiedchat.telegram.webhook_secret`` is configured (set via
    ``setWebhook(secret_token=...)``).
    """
    settings = get_settings()

    expected_secret = settings.unifiedchat.telegram.webhook_secret.get_secret_value()

    if expected_secret:
        if not secrets_equal(x_telegram_bot_api_secret_token, expected_secret):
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
