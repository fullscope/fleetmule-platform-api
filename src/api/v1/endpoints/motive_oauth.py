"""Motive connect: save an API key and register the webhook."""

from __future__ import annotations

import inspect
import re
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.motive.motive_service import (
    MotiveApiError,
    MotiveAuthError,
    generate_webhook_secret,
)
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.services import motive_credential_service
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.integration import (
    MotiveStatus,
    MotiveWebhookRegisterRequest,
    MotiveWebhookRegisterResult,
)
from src.services.motive_compat import (
    get_motive_service,
    is_webhook_registered,
    write_webhook_enabled,
)
from src.settings.settings import get_settings

logger = structlog.get_logger(__name__)
router = APIRouter()
_URL_RE = re.compile(r"https?://\S+")


def _public_register_error(exc: Exception) -> str:
    """Carrier-visible copy — no outbound URLs or env-var names."""
    cleaned = _URL_RE.sub("", str(exc)).strip(" :")
    return cleaned[:160] if cleaned else "Motive rejected webhook registration."


async def _get_motive_integration(
    db: AsyncSessionDep, client_id: int
) -> CarrierIntegration | None:
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.client_id == client_id,
            CarrierIntegration.provider == TelematicsProvider.motive,
        )
    )
    return result.first()


def _webhook_url(token: str) -> str:
    settings = get_settings()
    base = (settings.motive.webhook_base_url or settings.API_BASE_URL or "").rstrip("/")
    return f"{base}/api/v1/webhooks/motive/{token}"


def _new_motive_row(client_id: int) -> CarrierIntegration:
    return CarrierIntegration(
        client_id=client_id,
        provider=TelematicsProvider.motive,
        api_token_encrypted="",
        sync_interval_minutes=1440,
        status=IntegrationStatus.error,
    )


def _persist_webhook(
    integration: CarrierIntegration,
    *,
    webhook_id,
    webhook_secret: str,
    encryption_svc,
    enabled: bool | None,
) -> None:
    """Write webhook id/secret. Pass ``enabled`` only if core accepts it."""
    kwargs: dict = {
        "webhook_id": webhook_id,
        "webhook_secret": webhook_secret,
        "encryption_svc": encryption_svc,
    }
    if (
        "enabled"
        in inspect.signature(
            motive_credential_service.store_webhook_registration
        ).parameters
    ):
        kwargs["enabled"] = enabled
    motive_credential_service.store_webhook_registration(integration, **kwargs)
    write_webhook_enabled(integration, enabled)
    if (
        enabled is None
        and "enabled"
        not in inspect.signature(
            motive_credential_service.store_webhook_registration
        ).parameters
    ):
        logger.warning(
            "motive_store_webhook_registration_no_enabled_kwarg",
            integration_id=getattr(integration, "id", None),
        )


def _enqueue_driver_sync(integration_id: int | None) -> None:
    if integration_id is None:
        return
    try:
        from src.workers.celery_app import app as celery_app

        celery_app.send_task(
            "src.workers.tasks.motive_driver_sync.sync_motive_drivers_for_integration",
            args=[integration_id],
        )
    except Exception:
        logger.warning(
            "motive_driver_sync_enqueue_failed",
            integration_id=integration_id,
            exc_info=True,
        )


@router.get(
    "/status",
    response_model=MotiveStatus,
    tags=["agent:safety"],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="get_motive_status",
    openapi_extra=agent_brief(
        "Says whether this carrier's Motive connection has an API key saved and its safety-event webhook registered. Read-only; does not call Motive."
    ),
)
async def get_motive_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    integration = await _get_motive_integration(db, client.id)
    api_key_saved = bool(
        integration
        and motive_credential_service.get_api_key(integration, get_encryption_service())
    )
    return MotiveStatus(
        credentials_saved=api_key_saved,
        api_key_saved=api_key_saved,
        oauth_connected=api_key_saved,
        webhook_registered=bool(integration and is_webhook_registered(integration)),
        deployment_configured=True,
    )


@router.post(
    "/webhook/register",
    response_model=MotiveWebhookRegisterResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="register_motive_webhook",
)
async def register_motive_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: MotiveWebhookRegisterRequest,
) -> Any:
    """Save the API key (always) and reconcile the Motive webhook."""
    integration = await _get_motive_integration(db, client.id)
    if integration is None:
        integration = _new_motive_row(client.id)

    encryption_svc = get_encryption_service()
    motive_svc = get_motive_service()
    api_key = body.api_key.strip()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="API key is required"
        )
    motive_credential_service.store_api_key(integration, api_key, encryption_svc)
    if not integration.motive_webhook_token:
        integration.motive_webhook_token = (
            motive_credential_service.generate_webhook_routing_token()
        )
    # Persist the key before any Motive network call. A timeout or 500
    # during registration must not lose the credential the user just entered.
    await integration.save(db)

    try:
        company = await motive_svc.fetch_company(api_key)
        motive_credential_service.store_company(
            integration,
            company_id=str(company.get("id")) if company.get("id") else None,
            company_name=company.get("name"),
        )
    except Exception:
        logger.warning("motive_company_fetch_failed", client_id=client.id)

    secret = (
        motive_credential_service.get_webhook_secret(integration, encryption_svc)
        or generate_webhook_secret()
    )
    # Motive POSTs an activation probe during create/enable (separate request,
    # User-Agent: Ruby). Prod/staging 503 if the secret is not in the DB yet —
    # persist it before the outbound call so HMAC can verify.
    _persist_webhook(
        integration,
        webhook_id=None,
        webhook_secret=secret,
        encryption_svc=encryption_svc,
        enabled=None,
    )
    await integration.save(db)

    try:
        hook = await motive_svc.reconcile_webhook(
            api_key,
            url=_webhook_url(integration.motive_webhook_token),
            secret=secret,
        )
    except (
        MotiveApiError,
        MotiveAuthError,
        httpx.HTTPStatusError,
        httpx.RequestError,
    ) as exc:
        public_error = _public_register_error(exc)
        integration.status = IntegrationStatus.error
        integration.last_sync_error = (
            "API key saved, but Motive could not register the webhook. "
            "Confirm this server is reachable from the internet over HTTPS, "
            "then retry."
        )
        await integration.save(db)
        logger.warning(
            "motive_webhook_register_failed",
            client_id=client.id,
            integration_id=integration.id,
            error=str(exc),
        )
        return MotiveWebhookRegisterResult(
            webhook_registered=False,
            webhook_id=None,
            actions=[],
            enabled=False,
            error=public_error,
        )

    reported_enabled = hook.get("enabled")
    _persist_webhook(
        integration,
        webhook_id=hook.get("id"),
        webhook_secret=hook.get("secret") or secret,
        encryption_svc=encryption_svc,
        enabled=None if reported_enabled is None else bool(reported_enabled),
    )

    if reported_enabled is False:
        integration.status = IntegrationStatus.error
        integration.last_sync_error = (
            "Motive accepted the webhook but left it disabled — its "
            "verification request did not reach this deployment. Confirm "
            "the webhook URL is publicly reachable over HTTPS, then retry."
        )
        await integration.save(db)
        logger.warning(
            "motive_webhook_registered_but_disabled",
            client_id=client.id,
            integration_id=integration.id,
            webhook_id=hook.get("id"),
        )
        return MotiveWebhookRegisterResult(
            webhook_registered=False,
            webhook_id=str(hook.get("id")) if hook.get("id") else None,
            actions=list(hook.get("actions") or []),
            enabled=False,
        )

    integration.status = IntegrationStatus.active
    integration.last_sync_error = None
    await integration.save(db)
    _enqueue_driver_sync(integration.id)

    logger.info(
        "motive_webhook_registered",
        client_id=client.id,
        integration_id=integration.id,
        webhook_id=hook.get("id"),
        user_id=current_user.id,
    )
    return MotiveWebhookRegisterResult(
        webhook_registered=True,
        webhook_id=str(hook.get("id")) if hook.get("id") else None,
        actions=list(hook.get("actions") or []),
        enabled=True,
    )


@router.delete(
    "/webhook",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="deregister_motive_webhook",
)
async def deregister_motive_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> None:
    """Remove the Motive webhook. The API key stays stored."""
    integration = await _get_motive_integration(db, client.id)
    if integration is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Integration not found"
        )

    encryption_svc = get_encryption_service()
    webhook_id = motive_credential_service.get_webhook_id(integration)
    api_key = motive_credential_service.get_api_key(integration, encryption_svc)

    if webhook_id and api_key:
        try:
            await get_motive_service().delete_webhook(api_key, webhook_id)
        except MotiveApiError:
            logger.warning(
                "motive_webhook_deregister_failed",
                integration_id=integration.id,
                webhook_id=webhook_id,
            )

    motive_credential_service.clear_webhook_registration(integration)
    integration.status = IntegrationStatus.error
    integration.last_sync_error = (
        "Motive webhook deregistered — no safety events will be received."
    )
    await integration.save(db)
    logger.info(
        "motive_webhook_deregistered",
        client_id=client.id,
        integration_id=integration.id,
        user_id=current_user.id,
    )
