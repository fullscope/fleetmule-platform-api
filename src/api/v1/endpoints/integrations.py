"""Carrier integration endpoints (Samsara telematics, Datatruck TMS, QuickManage TMS)."""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.datatruck.datatruck_service import (
    get_datatruck_service,
)
from fleetmule_core.integrations.quickmanage.quickmanage_service import (
    get_quickmanage_service,
)
from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    TelematicsProvider,
)
from fleetmule_core.services import (
    datatruck_sync_service,
    quickmanage_sync_service,
    safety_event_service,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.integration import (
    CarrierIntegrationCreate,
    CarrierIntegrationRead,
    CarrierIntegrationUpdate,
    ValidateResult,
)
from src.schemas.safety_event import SyncResult
from src.settings import get_settings

router = APIRouter()
logger = structlog.get_logger(__name__)

# Maps SamsaraService.check_scopes() probe keys to the human-readable Samsara
# API token scope names shown in the UI / used in error messages.
_SAMSARA_SCOPE_NAMES: dict[str, str] = {
    "vehicles": "Read Vehicles",
    "drivers": "Read Drivers",
    "safety_events": "Read Safety Events & Scores",
}


async def _get_integration(
    db: AsyncSessionDep,
    client: ClientDep,
    integration_id: int,
) -> CarrierIntegration:
    """Load a CarrierIntegration by id and verify it belongs to the carrier."""
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.id == integration_id,
            CarrierIntegration.client_id == client.id,
        )
    )
    integration = result.first()
    if integration is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Integration not found",
        )
    return integration


def _set_company_name(
    integration: CarrierIntegration, company_name: str | None
) -> None:
    """Persist company_name on the integration's settings JSON column."""
    settings = dict(integration.settings or {})
    if company_name is None:
        settings.pop("company_name", None)
    else:
        settings["company_name"] = company_name.strip()
    integration.settings = settings or None


def _set_quickmanage_client_id(
    integration: CarrierIntegration, qm_client_id: str | None
) -> None:
    """Persist QuickManage client_id on the integration's settings JSON column."""
    settings = dict(integration.settings or {})
    if qm_client_id is None:
        settings.pop("quickmanage_client_id", None)
    else:
        settings["quickmanage_client_id"] = qm_client_id.strip()
    integration.settings = settings or None


@router.get(
    "/",
    response_model=list[CarrierIntegrationRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    tags=["agent:safety"],
    operation_id="list_integrations",
)
async def list_integrations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List all integrations for this carrier."""
    result = await db.exec(
        select(CarrierIntegration).where(CarrierIntegration.client_id == client.id)
    )
    return list(result.all())


@router.post(
    "/",
    response_model=CarrierIntegrationRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="create_integration",
)
async def create_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_in: CarrierIntegrationCreate,
) -> Any:
    """Create a new carrier integration. The API token is encrypted at rest."""
    encryption_svc = get_encryption_service()
    encrypted_token = encryption_svc.encrypt(integration_in.api_token)

    integration = CarrierIntegration(
        client_id=client.id,
        provider=integration_in.provider,
        api_token_encrypted=encrypted_token,
        region=integration_in.region,
        sync_interval_minutes=integration_in.sync_interval_minutes,
    )
    _set_company_name(integration, integration_in.company_name)
    _set_quickmanage_client_id(integration, integration_in.quickmanage_client_id)

    try:
        await integration.save(db)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Integration for provider '{integration_in.provider}' already exists for this carrier",
        ) from None
    logger.info(
        "integration_created",
        integration_id=integration.id,
        client_id=client.id,
        provider=integration_in.provider,
        user_id=current_user.id,
    )
    return integration


@router.get(
    "/{integration_id}",
    response_model=CarrierIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    tags=["agent:safety"],
    operation_id="get_integration",
)
async def get_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Get a single integration by id."""
    return await _get_integration(db, client, integration_id)


@router.patch(
    "/{integration_id}",
    response_model=CarrierIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="update_integration",
)
async def update_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
    integration_in: CarrierIntegrationUpdate,
) -> Any:
    """Partially update an integration. Re-encrypts the token if provided."""
    integration = await _get_integration(db, client, integration_id)
    update_data = integration_in.model_dump(exclude_unset=True)

    if "api_token" in update_data:
        encryption_svc = get_encryption_service()
        update_data["api_token_encrypted"] = encryption_svc.encrypt(
            update_data.pop("api_token")
        )

    if "company_name" in update_data:
        _set_company_name(integration, update_data.pop("company_name"))

    if "quickmanage_client_id" in update_data:
        _set_quickmanage_client_id(
            integration, update_data.pop("quickmanage_client_id")
        )

    for field, value in update_data.items():
        setattr(integration, field, value)

    await integration.save(db)
    logger.info(
        "integration_updated",
        integration_id=integration.id,
        client_id=client.id,
        user_id=current_user.id,
    )
    return integration


@router.delete(
    "/{integration_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    tags=["agent:safety"],
    operation_id="delete_integration",
)
async def delete_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> None:
    """Delete an integration."""
    integration = await _get_integration(db, client, integration_id)

    # Best-effort remote cleanup so a disconnected carrier's Samsara org
    # isn't left with a webhook pointing at us forever. Never blocks the
    # actual delete — a Samsara-side failure here (revoked token, network
    # blip, already-deleted resource) must not prevent the carrier from
    # disconnecting.
    if integration.samsara_webhook_id:
        try:
            encryption_svc = get_encryption_service()
            token = encryption_svc.decrypt(integration.api_token_encrypted)
            region = integration.region.value
            samsara_svc = get_samsara_service()
            if integration.samsara_alert_config_id:
                await samsara_svc.delete_alert_configuration(
                    token, region, integration.samsara_alert_config_id
                )
            await samsara_svc.delete_webhook(
                token, region, integration.samsara_webhook_id
            )
        except Exception:
            logger.warning(
                "integration_delete_webhook_cleanup_failed",
                integration_id=integration_id,
                client_id=client.id,
                exc_info=True,
            )

    await integration.delete(db)
    logger.info(
        "integration_deleted",
        integration_id=integration_id,
        client_id=client.id,
        user_id=current_user.id,
    )


@router.post(
    "/{integration_id}/validate",
    response_model=ValidateResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="validate_integration",
)
async def validate_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Validate the stored API credentials against the upstream provider."""
    integration = await _get_integration(db, client, integration_id)
    encryption_svc = get_encryption_service()
    token = encryption_svc.decrypt(integration.api_token_encrypted)

    try:
        if integration.provider == TelematicsProvider.datatruck:
            company_name = (integration.settings or {}).get("company_name")
            if not company_name:
                return ValidateResult(
                    valid=False, error="company_name missing from integration settings"
                )
            valid = await get_datatruck_service().validate_token(company_name, token)
        elif integration.provider == TelematicsProvider.quickmanage:
            qm_client_id = (integration.settings or {}).get("quickmanage_client_id")
            if not qm_client_id:
                return ValidateResult(
                    valid=False,
                    error="quickmanage_client_id missing from integration settings",
                )
            valid = await get_quickmanage_service().validate_credentials(
                qm_client_id, token
            )
        else:
            samsara_svc = get_samsara_service()
            # TODO: remove this hasattr fallback (and the paired
            # test_core_without_check_scopes_falls_back_to_validate_token
            # test) once the fleetmule-core pin in pyproject.toml is bumped
            # past v0.26.1 to a tag that includes check_scopes().
            if hasattr(samsara_svc, "check_scopes"):
                # Scope-aware validation: probe all 3 required scopes
                # concurrently so we can tell the user exactly which one is
                # missing instead of a generic "invalid token" error. Each
                # probe result is tri-state: True (2xx), False (401/403 —
                # definitively bad token/missing scope), or None
                # (indeterminate — other HTTP error or network failure;
                # Samsara-side or connectivity issue, not a scope problem).
                scope_results = await samsara_svc.check_scopes(
                    token, integration.region.value
                )
                missing_scopes = [
                    _SAMSARA_SCOPE_NAMES.get(key, key)
                    for key, ok in scope_results.items()
                    if ok is False
                ]
                indeterminate = any(ok is None for ok in scope_results.values())
                valid = all(ok is True for ok in scope_results.values())

                if valid:
                    error = None
                elif missing_scopes and len(missing_scopes) == len(scope_results):
                    error = (
                        "Invalid API token or wrong region — Samsara "
                        "rejected all requests."
                    )
                elif missing_scopes:
                    error = (
                        "API token is missing required scopes: "
                        f"{', '.join(missing_scopes)}. Edit the token in "
                        "Samsara (Settings → API Tokens) and enable them."
                    )
                elif indeterminate:
                    error = (
                        "Could not fully verify the connection — Samsara "
                        "returned a temporary error. Please try again in a "
                        "few minutes."
                    )
                else:
                    error = None

                logger.info(
                    "integration_validated",
                    integration_id=integration.id,
                    client_id=client.id,
                    provider=integration.provider,
                    valid=valid,
                    scopes=scope_results,
                    missing_scopes=missing_scopes,
                    user_id=current_user.id,
                )
                return ValidateResult(
                    valid=valid,
                    error=error,
                    scopes=scope_results,
                    missing_scopes=missing_scopes,
                )

            # Fallback: pinned fleetmule-core version predates check_scopes().
            valid = await samsara_svc.validate_token(token, integration.region.value)
    except Exception as e:
        logger.warning(
            "integration_validation_failed",
            integration_id=integration.id,
            client_id=client.id,
            user_id=current_user.id,
            provider=integration.provider,
            error=str(e),
        )
        return ValidateResult(valid=False, error=str(e))

    logger.info(
        "integration_validated",
        integration_id=integration.id,
        client_id=client.id,
        provider=integration.provider,
        valid=valid,
        user_id=current_user.id,
    )
    return ValidateResult(valid=valid)


@router.post(
    "/{integration_id}/sync",
    response_model=SyncResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    tags=["agent:safety"],
    operation_id="trigger_integration_sync",
)
async def trigger_sync(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Manually trigger a sync for this integration. Dispatches per provider:
    Samsara → safety events; Datatruck → trucks/trailers/drivers."""
    integration = await _get_integration(db, client, integration_id)
    encryption_svc = get_encryption_service()

    if integration.provider == TelematicsProvider.datatruck:
        datatruck_svc = get_datatruck_service()
        result = await datatruck_sync_service.sync_fleet(
            db, integration, datatruck_svc, encryption_svc
        )
        logger.info(
            "integration_sync_triggered",
            integration_id=integration.id,
            client_id=client.id,
            user_id=current_user.id,
            provider="datatruck",
            fetched=result["fetched"],
            created=result["created"],
            updated=result["updated"],
            error_count=len(result.get("errors", [])),
        )
        # SyncResult is fetched/created/updated — drop extras to fit schema.
        return {
            "fetched": result["fetched"],
            "created": result["created"],
            "updated": result["updated"],
            "summary": integration.last_sync_summary,
        }

    if integration.provider == TelematicsProvider.quickmanage:
        quickmanage_svc = get_quickmanage_service()
        result = await quickmanage_sync_service.sync_fleet(
            db, integration, quickmanage_svc, encryption_svc
        )
        logger.info(
            "integration_sync_triggered",
            integration_id=integration.id,
            client_id=client.id,
            user_id=current_user.id,
            provider="quickmanage",
            fetched=result["fetched"],
            created=result["created"],
            updated=result["updated"],
            error_count=len(result.get("errors", [])),
        )
        return {
            "fetched": result["fetched"],
            "created": result["created"],
            "updated": result["updated"],
            "summary": integration.last_sync_summary,
        }

    samsara_svc = get_samsara_service()
    result = await safety_event_service.sync_safety_events(
        db,
        integration,
        samsara_svc,
        encryption_svc,
    )
    logger.info(
        "integration_sync_triggered",
        integration_id=integration.id,
        client_id=client.id,
        user_id=current_user.id,
        provider="samsara",
        **{k: v for k, v in result.items() if k != "new_events"},
    )

    new_events = result.get("new_events", [])
    if new_events:
        try:
            from src.workers.tasks.safety_event_sync import (
                _dispatch_safety_notifications,
            )

            await _dispatch_safety_notifications(
                db,
                client.id,
                new_events,
                integration.id,
            )
        except Exception:
            logger.exception(
                "safety_notification_dispatch_failed",
                integration_id=integration.id,
                new_event_count=len(new_events),
            )

    # Auto-match drivers + sync safety scores (same as Celery task)
    try:
        match_result = await safety_event_service.auto_match_drivers(
            db,
            integration,
            samsara_svc,
            encryption_svc,
        )
        await db.commit()
        score_result = await safety_event_service.sync_driver_safety_scores(
            db,
            integration,
            samsara_svc,
            encryption_svc,
        )
        await db.commit()
        logger.info(
            "integration_sync_scores",
            integration_id=integration.id,
            matched=match_result.get("matched", 0),
            scores_updated=score_result.get("updated", 0),
        )
    except Exception:
        logger.exception(
            "integration_sync_scores_failed",
            integration_id=integration.id,
        )

    return {
        **{k: v for k, v in result.items() if k != "new_events"},
        "summary": integration.last_sync_summary,
    }


# Samsara trigger IDs subscribed for the safety-event webhook — see
# fleetmule_core.integrations.samsara.samsara_service.SamsaraService
# .create_alert_configuration for why these two specifically (5033: "A
# safety event occurred with a driver assigned", 5039: "A safety event
# occurred"; both are the current non-deprecated safety-event triggers).
_SAMSARA_SAFETY_EVENT_TRIGGER_IDS = [5033, 5039]


@router.post(
    "/{integration_id}/webhook",
    response_model=CarrierIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    tags=["agent:safety"],
    operation_id="register_integration_webhook",
)
async def register_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Register a Samsara webhook + alert configuration for this integration.

    One-time setup: creates a webhook pointed at this deployment's inbound
    URL, then an alert configuration that fires it on the safety-event
    triggers. Idempotent at the "already registered" level — if
    ``samsara_webhook_id`` is already set, this returns the integration
    unchanged rather than creating a duplicate registration in Samsara.

    Requires a Samsara API token with Write Webhooks + Write Alerts scopes,
    in addition to the read scopes needed for the polling sync — most
    already-connected carriers' tokens will need to be re-issued with those
    scopes before this can succeed.
    """
    integration = await _get_integration(db, client, integration_id)

    if integration.provider != TelematicsProvider.samsara:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook registration is only supported for Samsara integrations",
        )

    if integration.samsara_webhook_id:
        logger.info(
            "integration_webhook_already_registered",
            integration_id=integration.id,
            client_id=client.id,
        )
        return integration

    base_url = get_settings().API_BASE_URL.rstrip("/")
    if not base_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="APP_API_BASE_URL is not configured — cannot register a "
            "publicly reachable webhook URL",
        )

    import secrets

    encryption_svc = get_encryption_service()
    token = encryption_svc.decrypt(integration.api_token_encrypted)
    region = integration.region.value
    samsara_svc = get_samsara_service()

    webhook_token = secrets.token_urlsafe(32)
    webhook_url = f"{base_url}/api/v1/webhooks/samsara/{webhook_token}"

    try:
        webhook = await samsara_svc.create_webhook(
            token,
            region,
            name=f"FleetMule safety events — carrier {client.id}",
            url=webhook_url,
        )
        alert_config = await samsara_svc.create_alert_configuration(
            token,
            region,
            name=f"FleetMule safety events — carrier {client.id}",
            webhook_id=webhook["id"],
            trigger_type_ids=_SAMSARA_SAFETY_EVENT_TRIGGER_IDS,
        )
    except Exception as exc:
        logger.error(
            "integration_webhook_registration_failed",
            integration_id=integration.id,
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Samsara rejected the webhook registration — the API "
            "token may be missing Write Webhooks / Write Alerts scopes.",
        ) from exc

    integration.samsara_webhook_id = webhook["id"]
    integration.samsara_webhook_secret_encrypted = encryption_svc.encrypt(
        webhook["secretKey"]
    )
    integration.samsara_alert_config_id = alert_config["id"]
    integration.samsara_webhook_token = webhook_token
    await integration.save(db)

    logger.info(
        "integration_webhook_registered",
        integration_id=integration.id,
        client_id=client.id,
        user_id=current_user.id,
        samsara_webhook_id=webhook["id"],
        samsara_alert_config_id=alert_config["id"],
    )
    return integration


@router.delete(
    "/{integration_id}/webhook",
    response_model=CarrierIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    tags=["agent:safety"],
    operation_id="deregister_integration_webhook",
)
async def deregister_webhook(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Remove the Samsara webhook + alert configuration for this integration.

    Leaves the integration itself intact (falls back to polling-only). Best
    effort against the Samsara API — local fields are always cleared even if
    the remote delete fails, so a stale/already-deleted remote resource never
    blocks disconnecting locally.
    """
    integration = await _get_integration(db, client, integration_id)

    if not integration.samsara_webhook_id:
        return integration

    encryption_svc = get_encryption_service()
    token = encryption_svc.decrypt(integration.api_token_encrypted)
    region = integration.region.value
    samsara_svc = get_samsara_service()

    if integration.samsara_alert_config_id:
        try:
            await samsara_svc.delete_alert_configuration(
                token, region, integration.samsara_alert_config_id
            )
        except Exception:
            logger.warning(
                "integration_alert_config_delete_failed",
                integration_id=integration.id,
                exc_info=True,
            )

    try:
        await samsara_svc.delete_webhook(token, region, integration.samsara_webhook_id)
    except Exception:
        logger.warning(
            "integration_webhook_delete_failed",
            integration_id=integration.id,
            exc_info=True,
        )

    integration.samsara_webhook_id = None
    integration.samsara_webhook_secret_encrypted = None
    integration.samsara_alert_config_id = None
    integration.samsara_webhook_token = None
    await integration.save(db)

    logger.info(
        "integration_webhook_deregistered",
        integration_id=integration.id,
        client_id=client.id,
        user_id=current_user.id,
    )
    return integration
