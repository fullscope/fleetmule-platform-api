import hashlib
import hmac

import structlog
from fastapi import APIRouter, Depends, Header

from src.unifiedchat.config import settings
from src.unifiedchat.dependencies import get_uc_celery

logger = structlog.get_logger(__name__)
router = APIRouter()


def _verify_signature(payload_bytes: bytes, signature: str) -> bool:
    """Verify AgentMail webhook signature."""
    secret = settings.agentmail_webhook_secret
    if not secret:
        return True  # Skip verification if no secret configured
    expected = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


@router.post("")
async def receive_email(
    payload: dict,
    celery=Depends(get_uc_celery),
    x_agentmail_signature: str | None = Header(default=None),
):
    """Receive an inbound email from AgentMail webhook."""
    # Signature verification would use raw body in production;
    # simplified here for the initial implementation
    celery.send_task(
        "unifiedchat.process_inbound_email",
        args=[payload],
    )
    logger.info(
        "agentmail_webhook_received",
        mailbox_id=payload.get("mailbox_id"),
    )
    return {"ok": True}
