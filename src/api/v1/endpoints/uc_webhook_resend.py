import json

import structlog
from fastapi import APIRouter, Header, HTTPException, Request

from src.api.v1.endpoints.auth import limiter
from src.settings.settings import get_settings
from src.utils.svix_sig import verify_svix_signature
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


def _get_webhook_secret() -> str:
    """Resolve the Svix signing secret from config (empty = skip verification)."""
    return get_settings().unifiedchat.resend.webhook_secret.get_secret_value()


@router.post("")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT)
async def receive_email(
    request: Request,
    svix_id: str | None = Header(default=None),
    svix_timestamp: str | None = Header(default=None),
    svix_signature: str | None = Header(default=None),
):
    """Receive an inbound email from Resend's webhook.

    Resend delivers an ``email.received`` event (Svix-signed) with the
    received message under ``data``. The handler verifies the Svix signature
    (when a secret is configured) then dispatches the payload to the shared
    Celery inbound-email task, tagged ``provider="resend"`` so the worker
    applies Resend payload normalization.
    """
    raw_body = await request.body()

    secret = _get_webhook_secret()
    if secret:
        # When a secret is configured, the Svix headers are REQUIRED.
        if not (svix_id and svix_timestamp and svix_signature):
            logger.warning("resend_uc_webhook_missing_signature")
            raise HTTPException(status_code=403, detail="Missing webhook signature")
        if not verify_svix_signature(
            raw_body,
            svix_id=svix_id,
            svix_timestamp=svix_timestamp,
            svix_signature=svix_signature,
            secret=secret,
        ):
            logger.warning("resend_uc_webhook_invalid_signature")
            raise HTTPException(status_code=403, detail="Invalid webhook signature")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "resend_uc_webhook_secret_not_configured_in_strict_env", env=env
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning("resend_uc_webhook_no_secret_configured")

    try:
        payload: dict = json.loads(raw_body)
    except json.JSONDecodeError:
        logger.warning("resend_uc_webhook_invalid_json")
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from None

    event_type = payload.get("type")
    # Only inbound deliveries carry a message to ingest; ack everything else.
    if event_type != "email.received":
        logger.info("resend_uc_webhook_ignored_event", event_type=event_type)
        return {"ok": True}

    celery_app.send_task(
        "src.workers.tasks.uc_email.process_inbound_email",
        args=[payload],
        kwargs={"provider": "resend"},
    )
    data = payload.get("data") or {}
    logger.info(
        "resend_uc_webhook_received",
        event_type=event_type,
        from_=data.get("from"),
        subject=data.get("subject"),
    )
    return {"ok": True}
