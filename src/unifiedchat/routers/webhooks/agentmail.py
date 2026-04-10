import hashlib
import hmac
import json

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Request

from src.unifiedchat.config import settings as uc_settings
from src.unifiedchat.dependencies import get_uc_celery

logger = structlog.get_logger(__name__)
router = APIRouter()

# Module-level cache for the webhook secret discovered during registration.
# Populated by ``register_agentmail_webhook()`` at startup.
_webhook_secret: str | None = None


def set_webhook_secret(secret: str) -> None:
    """Store the webhook secret returned by AgentMail registration."""
    global _webhook_secret
    _webhook_secret = secret


def _get_webhook_secret() -> str:
    """Resolve the webhook HMAC secret (auto-discovered → UC config → skip)."""
    if _webhook_secret:
        return _webhook_secret
    return uc_settings.agentmail_webhook_secret


def _verify_signature(raw_body: bytes, signature: str) -> bool:
    """Verify AgentMail webhook HMAC-SHA256 signature."""
    secret = _get_webhook_secret()
    if not secret:
        return True  # Skip verification if no secret configured
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


@router.post("")
async def receive_email(
    request: Request,
    celery=Depends(get_uc_celery),
    x_agentmail_signature: str | None = Header(default=None),
):
    """Receive an inbound email from AgentMail webhook.

    AgentMail sends a ``message.received`` event with the full ``Message``
    object as the payload.  The handler verifies the HMAC-SHA256 signature
    (when a secret is configured) then dispatches the payload to a Celery
    background task for processing.
    """
    raw_body = await request.body()

    if x_agentmail_signature and not _verify_signature(raw_body, x_agentmail_signature):
        logger.warning("agentmail_webhook_invalid_signature")
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    payload: dict = json.loads(raw_body)

    celery.send_task(
        "unifiedchat.process_inbound_email",
        args=[payload],
    )
    logger.info(
        "agentmail_webhook_received",
        inbox_id=payload.get("inbox_id"),
        from_=payload.get("from"),
        subject=payload.get("subject"),
    )
    return {"ok": True}
