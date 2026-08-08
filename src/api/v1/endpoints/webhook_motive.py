"""Motive safety-event webhook receiver.

Motive gives the endpoint a **3-second budget** — "your server must accept
the connection and respond within 3 seconds or the request will be assumed
to have failed" — and then retries at 1 min / 1 h / 6 h. So this handler does
the minimum: one indexed lookup to route, one HMAC to authenticate, then
hands off to Celery. All database writes happen in the worker.

Response contract (Motive-specific, and load-bearing):
  200/201 -> final, no retry
  403     -> invalid signature, no retry
  4xx/5xx -> retried on the ladder above

That is why unknown routing tokens and unhandled actions return **200**
rather than 404: a 4xx would put Motive into a ~7-hour retry loop for a
delivery we will never accept.
"""

from __future__ import annotations

import json

import structlog
from fastapi import APIRouter, Header, HTTPException, Request
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.motive.constants import MOTIVE_SAFETY_ACTIONS
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.services import motive_credential_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.settings.settings import get_settings
from src.utils.motive_sig import verify_motive_signature
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()

#: Same constant the registrar subscribes with — never redefine it here, or
#: the filter and the subscription can silently drift apart.
_SAFETY_ACTIONS = frozenset(MOTIVE_SAFETY_ACTIONS)


async def _resolve_by_webhook_token(
    db: AsyncSessionDep, token: str
) -> CarrierIntegration | None:
    """Route a delivery to its carrier via the indexed routing token."""
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.motive_webhook_token == token,
            CarrierIntegration.provider == TelematicsProvider.motive,
        )
    )
    return result.first()


@router.post("/{carrier_token}")
@limiter.limit(lambda: get_settings().WEBHOOK_RATE_LIMIT_TELEMATICS)
async def receive_motive_webhook(
    carrier_token: str,
    request: Request,
    db: AsyncSessionDep,
    x_kt_webhook_signature: str | None = Header(default=None),
) -> dict:
    """Receive one Motive webhook delivery."""
    # Dark-launch gate. Ack rather than error: a 4xx/5xx would put Motive into
    # its ~7-hour retry ladder for deliveries this deployment will not process.
    if not get_settings().motive.enabled:
        logger.info("motive_webhook_dropped_feature_disabled")
        return {"ok": True}

    # Raw bytes before any parsing — the HMAC is over the exact payload.
    raw_body = await request.body()

    integration = await _resolve_by_webhook_token(db, carrier_token)
    if integration is None:
        # Unknown or rotated token (e.g. a webhook we already deregistered
        # that Motive has not stopped sending). Ack so the retry ladder ends.
        logger.warning("motive_webhook_unknown_token")
        return {"ok": True}

    # Resolution deliberately precedes verification: the per-carrier secret
    # is only knowable once the carrier is known, so the HMAC is computed
    # exactly once rather than trialled against every integration.
    encryption_svc = get_encryption_service()
    secret = motive_credential_service.get_webhook_secret(integration, encryption_svc)

    if secret:
        if not x_kt_webhook_signature:
            logger.warning(
                "motive_webhook_missing_signature", integration_id=integration.id
            )
            raise HTTPException(status_code=403, detail="Missing webhook signature")
        if not verify_motive_signature(raw_body, x_kt_webhook_signature, secret):
            logger.warning(
                "motive_webhook_invalid_signature", integration_id=integration.id
            )
            raise HTTPException(status_code=403, detail="Invalid webhook signature")
    else:
        env = get_settings().ENV
        if env in ("prod", "staging"):
            logger.error(
                "motive_webhook_secret_not_configured_in_strict_env",
                env=env,
                integration_id=integration.id,
            )
            raise HTTPException(
                status_code=503,
                detail="Webhook signature verification not configured",
            )
        logger.warning(
            "motive_webhook_no_secret_configured", integration_id=integration.id
        )

    try:
        payload: dict = json.loads(raw_body)
    except json.JSONDecodeError:
        logger.warning("motive_webhook_invalid_json", integration_id=integration.id)
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from None

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    # Ack-and-drop anything that is not a safety event. Motive publishes no
    # authoritative action list, so an unrecognised action must be inert
    # rather than an error — logged so newly published names surface.
    action = payload.get("action")
    if action not in _SAFETY_ACTIONS:
        logger.info(
            "motive_webhook_unhandled_action",
            action=action,
            integration_id=integration.id,
        )
        return {"ok": True}

    if integration.status == IntegrationStatus.inactive:
        logger.info(
            "motive_webhook_integration_inactive", integration_id=integration.id
        )
        return {"ok": True}

    celery_app.send_task(
        "src.workers.tasks.motive_safety_event.process_motive_safety_event",
        args=[payload],
        kwargs={"integration_id": integration.id},
    )

    logger.info(
        "motive_webhook_received",
        action=action,
        integration_id=integration.id,
        carrier_id=integration.client_id,
        external_event_id=str(payload.get("id") or ""),
    )
    return {"ok": True}
