"""Carrier integration endpoints (Samsara telematics, Datatruck TMS, QuickManage TMS)."""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import EncryptionError, get_encryption_service
from fleetmule_core.integrations.datatruck.datatruck_service import (
    get_datatruck_service,
)
from fleetmule_core.integrations.quickmanage.quickmanage_service import (
    get_quickmanage_service,
)
from fleetmule_core.integrations.samsara.samsara_service import (
    SAFETY_EVENT_BEHAVIORS,
    get_samsara_service,
)
from fleetmule_core.models.carrier_integration import (
    TELEMATICS_PROVIDERS,
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
    is_screening_provider,
)
from fleetmule_core.services import (
    datatruck_sync_service,
    quickmanage_sync_service,
    safety_event_service,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.integration import (
    CarrierIntegrationCreate,
    CarrierIntegrationRead,
    CarrierIntegrationUpdate,
    ValidateResult,
)
from src.schemas.safety_event import SyncResult
from src.settings.settings import get_settings

#: What a failed validation reports. The cause is logged; the result goes to
#: the settings page and to Molly, and exception text can carry provider URLs,
#: decryption errors and SQL.
VALIDATION_FAILED = (
    "Could not validate this integration. Check the credentials, or reconnect "
    "it and try again."
)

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
    """Load a telematics CarrierIntegration and verify it belongs to the carrier.

    ``carrier_integrations`` holds screening providers (AccuSource, Quest,
    MedStop) alongside the telematics ones, but every route in this module
    assumes the telematics shape: one API token in ``api_token_encrypted``, a
    provider dispatch that falls through to Samsara, webhook management. Handed
    a screening row, ``validate`` would decrypt that carrier's AccuSource client
    secret or MedStop password and send it to Samsara as a bearer token.

    So the family check lives here rather than in each route — one gate for
    GET/PATCH/DELETE/validate/sync/webhook, and the next route added to this
    module inherits it. Screening rows are managed through
    ``/integrations/screening/{provider}``.

    404 rather than 403: to a caller of *this* router the id does not exist.
    """
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.id == integration_id,
            CarrierIntegration.client_id == client.id,
        )
    )
    integration = result.first()
    if integration is None or is_screening_provider(integration.provider):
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


async def _motive_access_token(
    db: AsyncSessionDep, integration: CarrierIntegration, encryption_svc
) -> str:
    """Return the stored Motive API key."""
    from fleetmule_core.integrations.motive.motive_service import MotiveAuthError
    from fleetmule_core.services import motive_credential_service

    _ = db
    api_key = motive_credential_service.get_api_key(integration, encryption_svc)
    if not api_key:
        raise MotiveAuthError("No Motive API key stored — the carrier must reconnect.")
    return api_key


async def _validate_motive(
    db: AsyncSessionDep, integration: CarrierIntegration, encryption_svc
) -> ValidateResult:
    """Confirm the API key works and the webhook is still enabled."""
    from fleetmule_core.integrations.motive.constants import MOTIVE_SAFETY_ACTIONS
    from fleetmule_core.integrations.motive.motive_service import (
        MotiveApiError,
        MotiveAuthError,
    )

    from src.services.motive_compat import get_motive_service

    motive_svc = get_motive_service()

    try:
        api_key = await _motive_access_token(db, integration, encryption_svc)
    except MotiveAuthError:
        integration.status = IntegrationStatus.error
        integration.last_sync_error = (
            "Motive API key is missing or invalid — reconnect required."
        )
        await integration.save(db)
        return ValidateResult(
            valid=False,
            error="Motive API key is missing or invalid — reconnect the integration.",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "integration_validation_failed",
            integration_id=integration.id,
            provider="motive",
            error=str(exc),
        )
        return ValidateResult(valid=False, error=VALIDATION_FAILED)

    from src.services.motive_compat import is_webhook_registered as _motive_hook_on

    if not _motive_hook_on(integration):
        return ValidateResult(
            valid=False,
            error=(
                "Motive has an API key, but the webhook is not enabled. "
                "Retry Connect once this deployment is reachable over HTTPS."
            ),
        )

    expected_url = _webhook_url_for(integration)
    try:
        hooks = await motive_svc.list_webhooks(api_key)
    except MotiveApiError:
        return ValidateResult(
            valid=False,
            error=(
                "Could not reach Motive to verify the webhook. The API key "
                "may have been rotated."
            ),
        )

    mine = next((h for h in hooks if h.get("url") == expected_url), None)
    if mine is None:
        return ValidateResult(
            valid=False,
            error=(
                "The Motive webhook is missing — it may have been deleted in "
                "the Motive console. Re-register to resume receiving events."
            ),
        )
    if not mine.get("enabled") or set(mine.get("actions") or []) != set(
        MOTIVE_SAFETY_ACTIONS
    ):
        return ValidateResult(
            valid=False,
            error=(
                "The Motive webhook was disabled or modified — re-register to "
                "restore real-time safety events."
            ),
        )

    if integration.status != IntegrationStatus.active:
        integration.status = IntegrationStatus.active
        integration.last_sync_error = None
        await integration.save(db)

    return ValidateResult(valid=True)


def _webhook_url_for(integration: CarrierIntegration) -> str:
    settings = get_settings()
    base = (settings.motive.webhook_base_url or settings.API_BASE_URL or "").rstrip("/")
    return f"{base}/api/v1/webhooks/motive/{integration.motive_webhook_token}"


async def _sync_motive_drivers(
    db: AsyncSessionDep, integration: CarrierIntegration, encryption_svc
) -> dict:
    """Refresh Motive driver mappings and back-fill unmatched safety events."""
    from fleetmule_core.services import motive_driver_sync_service
    from fleetmule_core.services.integration_sync_summary import format_sync_summary

    from src.services.motive_compat import get_motive_service

    access_token = await _motive_access_token(db, integration, encryption_svc)

    result = await motive_driver_sync_service.sync_motive_drivers(
        db,
        integration,
        get_motive_service(),
        encryption_svc,
        access_token=access_token,
    )
    await db.commit()

    integration.last_sync_at = datetime.now(UTC)
    integration.last_sync_error = None
    integration.last_sync_summary = format_sync_summary(
        {
            "Drivers matched": {
                "new": result.get("matched", 0),
                "updated": result.get("events_backfilled", 0),
            }
        }
    )
    await integration.save(db)
    return result


@router.get(
    "/",
    response_model=list[CarrierIntegrationRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    tags=["agent:safety"],
    operation_id="list_integrations",
    openapi_extra=agent_brief(
        "Lists the carrier's telematics/TMS connections (Samsara, Motive, Datatruck, QuickManage) with status and last sync. Not drug-test or MVR vendors."
    ),
)
async def list_integrations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List this carrier's telematics/TMS integrations.

    Filtered to the telematics family: screening providers share this table but
    are not telematics connectors, and this route is ``agent:safety``-tagged —
    an unfiltered list would put AccuSource/Quest/MedStop rows into a telematics
    agent's tool result. Screening state comes from
    ``GET /integrations/screening/``.
    """
    result = await db.exec(
        select(CarrierIntegration).where(
            CarrierIntegration.client_id == client.id,
            CarrierIntegration.provider.in_(TELEMATICS_PROVIDERS),
        )
    )
    rows = list(result.all())

    from fleetmule_core.services import motive_credential_service

    payload = []
    for row in rows:
        item = CarrierIntegrationRead.model_validate(row)
        if row.provider == TelematicsProvider.motive:
            api_key_saved = bool(
                motive_credential_service.get_api_key(row, get_encryption_service())
            )
            item.credentials_saved = api_key_saved
            item.oauth_connected = api_key_saved
        payload.append(item)
    return payload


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
    """Create a new telematics integration. The API token is encrypted at rest."""
    if is_screening_provider(integration_in.provider):
        # This route writes one opaque api_token and none of the per-vendor
        # fields a screening provider requires, so it would create a row that
        # looks connected and can never resolve. Those go through
        # PUT /integrations/screening/{provider}, which validates against the
        # provider's field spec.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"'{integration_in.provider}' is a screening provider. "
                "Connect it under Settings → Integrations → Screening."
            ),
        )

    if integration_in.provider == TelematicsProvider.motive:
        # Motive rows are created by the Motive connect endpoint when the
        # API key is saved. Allowing a generic create here would block the
        # real connect flow via uq_carrier_provider.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Motive integrations are created through the Motive connect "
                "flow, not this endpoint. Use Settings → Integrations → "
                "Providers → Connect Motive."
            ),
        )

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
    openapi_extra=agent_brief(
        "Shows one telematics/TMS connection: provider, status, last sync time, error and summary, webhook state. Credentials are never returned.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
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
        # Reconnecting with a fresh token is how a carrier recovers from a
        # prior credential failure (e.g. an unreadable/corrupted stored
        # token that flipped status -> error) — clear that state unless the
        # caller explicitly set status/last_sync_error in this same request.
        update_data.setdefault("status", IntegrationStatus.active)
        update_data.setdefault("last_sync_error", None)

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
    openapi_extra=agent_action(
        "delete_record",
        brief="Disconnects and deletes a telematics integration (Samsara/Motive) and removes its webhook. Data syncing stops. No undo. Confirm first.",
        params={"integration_id": "Id of the integration; list_integrations."},
    ),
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

    if integration.provider == TelematicsProvider.motive:
        try:
            from fleetmule_core.services import motive_credential_service

            from src.services.motive_compat import get_motive_service

            encryption_svc = get_encryption_service()
            webhook_id = motive_credential_service.get_webhook_id(integration)
            api_key = motive_credential_service.get_api_key(integration, encryption_svc)
            if webhook_id and api_key:
                await get_motive_service().delete_webhook(api_key, webhook_id)
        except Exception:
            logger.warning(
                "motive_webhook_deregister_on_delete_failed",
                integration_id=integration_id,
                client_id=client.id,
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

    if integration.provider == TelematicsProvider.motive:
        return await _validate_motive(db, integration, encryption_svc)

    try:
        token = encryption_svc.decrypt(integration.api_token_encrypted)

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
            async with get_quickmanage_service() as quickmanage_svc:
                valid = await quickmanage_svc.validate_credentials(qm_client_id, token)
        else:
            samsara_svc = get_samsara_service()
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
            # `driver_roster_empty` rides along in the same dict but is NOT
            # a scope probe — it reports whether the carrier's Samsara org
            # has any driver profiles. Pop it out before the scope maths
            # below, which treat every remaining key as a probe result.
            # Leaving it in would be actively wrong: a healthy carrier with
            # drivers yields False, which `missing_scopes`/`valid` would
            # read as a failed scope and report as a broken token; while an
            # empty roster yields True and would pass as fully valid.
            # `.pop(..., None)` also covers a pinned fleetmule-core that
            # predates the flag — the key is simply absent.
            driver_roster_empty = scope_results.pop("driver_roster_empty", None)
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
                    "Invalid API token or wrong region — Samsara rejected all requests."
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
                driver_roster_empty=driver_roster_empty,
                user_id=current_user.id,
            )
            return ValidateResult(
                valid=valid,
                error=error,
                scopes=scope_results,
                missing_scopes=missing_scopes,
                driver_roster_empty=driver_roster_empty,
            )
    except Exception as e:
        logger.warning(
            "integration_validation_failed",
            integration_id=integration.id,
            client_id=client.id,
            user_id=current_user.id,
            provider=integration.provider,
            error=str(e),
        )
        return ValidateResult(valid=False, error=VALIDATION_FAILED)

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
    openapi_extra=agent_action(
        "other",
        brief="Sync now. Moves only Samsara safety events, Motive driver matching, Datatruck/QuickManage fleet units. Never driver documents, MVRs, medical cards.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
)
async def trigger_sync(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Manually trigger a sync for this integration. Dispatches per provider:
    Samsara → safety events; Datatruck → trucks/trailers/drivers.

    The whole dispatch is wrapped in a try/except that converts any
    unhandled exception into an HTTPException(502): an unhandled 500 bypasses
    CORSMiddleware and the browser reports a bare CORS failure instead of the
    real error, so provider failures must always come back as a structured,
    CORS'd response.
    """
    integration = await _get_integration(db, client, integration_id)
    # Read before the sync: it commits, which expires the instance, and the
    # sync raises ValueError for this one case the carrier can correct.
    datatruck_missing_company = (
        integration.provider == TelematicsProvider.datatruck
        and not (integration.settings or {}).get("company_name")
    )

    try:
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
            # ``async with`` so the service's connection pool is closed when
            # the sync ends — it holds one client across the whole hydration
            # fan-out rather than opening one per record.
            async with get_quickmanage_service() as quickmanage_svc:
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

        if integration.provider == TelematicsProvider.motive:
            # Motive is webhook-driven — there is nothing to poll. The only
            # pull operation is driver mapping, which safety events depend
            # on because Motive webhooks carry driver_id with no name.
            result = await _sync_motive_drivers(db, integration, encryption_svc)
            logger.info(
                "integration_sync_triggered",
                integration_id=integration.id,
                client_id=client.id,
                user_id=current_user.id,
                provider="motive",
                matched=result.get("matched", 0),
                unmatched=result.get("unmatched", 0),
            )
            return {
                "fetched": result.get("matched", 0) + result.get("unmatched", 0),
                "created": result.get("matched", 0),
                "updated": result.get("events_backfilled", 0),
                "summary": integration.last_sync_summary,
            }

        # Samsara. Kept as an explicit branch (rather than a bare `else`) so
        # a future provider cannot silently fall into the Samsara code path.
        if integration.provider != TelematicsProvider.samsara:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Sync is not supported for provider '{integration.provider}'",
            )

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
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "integration_sync_failed",
            integration_id=integration_id,
            client_id=client.id,
            user_id=current_user.id,
            provider=str(integration.provider),
            error=str(exc),
            exc_info=True,
        )
        if datatruck_missing_company and isinstance(exc, ValueError):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "This integration has no company name set. "
                    "Add it in the integration settings, then sync again."
                ),
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Sync failed",
        ) from exc


# Samsara trigger IDs subscribed for the safety-event webhook — see
# fleetmule_core.integrations.samsara.samsara_service.SamsaraService
# .create_alert_configuration for why these two specifically (5033: "A
# safety event occurred with a driver assigned", 5039: "A safety event
# occurred"; both are the current non-deprecated safety-event triggers).
# Trigger 5039 ("A safety event occurred") with an explicit safetyBehavior
# list (SAFETY_EVENT_BEHAVIORS, imported at top) — payload shape verified
# against the live Samsara API (2026-08-08). 5039 also covers
# driver-assigned events, so 5033 is not needed separately.


@router.post(
    "/{integration_id}/webhook",
    response_model=CarrierIntegrationRead,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    tags=["agent:safety"],
    operation_id="register_integration_webhook",
    openapi_extra=agent_action(
        "update_settings",
        brief="Registers the Samsara webhook and alert at Samsara so safety events arrive live. Samsara only; no-op if set; deregister_integration_webhook undoes it.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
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
    try:
        token = encryption_svc.decrypt(integration.api_token_encrypted)
    except EncryptionError as exc:
        # Stored credential can't be decrypted (legacy format, key rotation,
        # or corruption) — same failure mode validate_integration reports as
        # valid=False. Surface a clean 400 instead of an unhandled 500.
        logger.error(
            "integration_webhook_token_decrypt_failed",
            integration_id=integration.id,
            client_id=client.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Stored Samsara API token could not be decrypted — "
            "re-save the integration credentials, then try again",
        ) from exc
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
            behaviors=SAFETY_EVENT_BEHAVIORS,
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
    openapi_extra=agent_action(
        "update_settings",
        brief="Removes the Samsara webhook and alert and clears them locally; the integration stays, events fall back to polling. register_integration_webhook undoes it.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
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
    try:
        token = encryption_svc.decrypt(integration.api_token_encrypted)
    except EncryptionError:
        # Undecryptable stored credential must not block a local disconnect —
        # skip the best-effort remote cleanup and just clear local fields
        # (matching this endpoint's "remote failures never block" contract).
        logger.warning(
            "integration_webhook_deregister_token_decrypt_failed",
            integration_id=integration.id,
            client_id=client.id,
        )
        token = None
    region = integration.region.value
    samsara_svc = get_samsara_service()

    if token is not None and integration.samsara_alert_config_id:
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

    if token is not None:
        try:
            await samsara_svc.delete_webhook(
                token, region, integration.samsara_webhook_id
            )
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
