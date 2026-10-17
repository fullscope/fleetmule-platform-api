"""Motive webhook receiver.

Ack quickly (Motive's 3s budget), then process in Celery.

  200 — accepted, unknown token, probe, or unhandled action (stops retries)
  403 — bad HMAC (Motive does not retry)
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
_SAFETY_ACTIONS = frozenset(MOTIVE_SAFETY_ACTIONS)


async def _resolve_by_webhook_token(
    db: AsyncSessionDep, token: str
) -> CarrierIntegration | None:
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
    raw_body = await request.body()

    integration = await _resolve_by_webhook_token(db, carrier_token)
    if integration is None:
        logger.warning("motive_webhook_unknown_token")
        return {"ok": True}

    secret = motive_credential_service.get_webhook_secret(
        integration, get_encryption_service()
    )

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
    elif get_settings().ENV in ("prod", "staging"):
        logger.error(
            "motive_webhook_secret_not_configured_in_strict_env",
            env=get_settings().ENV,
            integration_id=integration.id,
        )
        raise HTTPException(
            status_code=503,
            detail="Webhook signature verification not configured",
        )
    else:
        logger.warning(
            "motive_webhook_no_secret_configured", integration_id=integration.id
        )

    try:
        payload = json.loads(raw_body)
    except ValueError:  # malformed, or not UTF-8 (UnicodeDecodeError)
        logger.info("motive_webhook_non_json_body_acked", integration_id=integration.id)
        return {"ok": True}

    if not isinstance(payload, dict):
        logger.info(
            "motive_webhook_non_object_body_acked",
            integration_id=integration.id,
            body_preview=str(payload)[:120],
        )
        return {"ok": True}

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
