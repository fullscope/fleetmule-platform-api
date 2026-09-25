import hashlib
import hmac
import json

import structlog
from fastapi import APIRouter, Header, HTTPException, Request

from src.api.v1.endpoints.auth import limiter
from src.settings.settings import get_settings
from src.utils.secret_compare import secrets_equal
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _get_webhook_secret() -> str:
    """Resolve the webhook HMAC secret from config (empty = skip verification)."""
    return get_settings().agentmail.webhook_secret.get_secret_value()


def _verify_signature(raw_body: bytes, signature: str) -> bool:
    """Verify AgentMail webhook HMAC-SHA256 signature."""
    secret = _get_webhook_secret()
    if not secret:
        return True  # Skip verification if no secret configured
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return secrets_equal(signature, expected)


@router.post("")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def receive_email(
    request: Request,
    x_agentmail_signature: str | None = Header(default=None),
):
    """Receive an inbound email from AgentMail webhook.

    AgentMail sends a ``message.received`` event with the full ``Message``
    object as the payload.  The handler verifies the HMAC-SHA256 signature
    (when a secret is configured) then dispatches the payload to a Celery
    background task for processing.
    """
    raw_body = await request.body()

    secret = _get_webhook_secret()
    if secret:
        # When a secret is configured, signature header is REQUIRED
        if not x_agentmail_signature:
            logger.warning("agentmail_webhook_missing_signature")
            raise HTTPException(status_code=403, detail="Missing webhook signature")
        if not _verify_signature(raw_body, x_agentmail_signature):
            logger.warning("agentmail_webhook_invalid_signature")
            raise HTTPException(status_code=403, detail="Invalid webhook signature")

    try:
        payload: dict = json.loads(raw_body)
    except json.JSONDecodeError:
        logger.warning("agentmail_webhook_invalid_json")
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from None

    celery_app.send_task(
        "src.workers.tasks.uc_email.process_inbound_email",
        args=[payload],
    )
    msg = payload.get("message") or {}
    logger.info(
        "agentmail_webhook_received",
        event_type=payload.get("event_type"),
        inbox_id=msg.get("inbox_id"),
        from_=msg.get("from_") or msg.get("from"),
        subject=msg.get("subject"),
    )
    return {"ok": True}
