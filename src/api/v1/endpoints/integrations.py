"""Carrier integration endpoints (Samsara telematics)."""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
from fleetmule_core.models.carrier_integration import CarrierIntegration
from fleetmule_core.services import safety_event_service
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

router = APIRouter()
logger = structlog.get_logger(__name__)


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


@router.get(
    "/",
    response_model=list[CarrierIntegrationRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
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
)
async def delete_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> None:
    """Delete an integration."""
    integration = await _get_integration(db, client, integration_id)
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
)
async def validate_integration(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Validate the stored API token against the Samsara API."""
    integration = await _get_integration(db, client, integration_id)
    encryption_svc = get_encryption_service()
    token = encryption_svc.decrypt(integration.api_token_encrypted)

    samsara_svc = get_samsara_service()
    try:
        valid = await samsara_svc.validate_token(token, integration.region.value)
    except Exception as e:
        logger.warning(
            "integration_validation_failed",
            integration_id=integration.id,
            client_id=client.id,
            user_id=current_user.id,
            error=str(e),
        )
        return ValidateResult(valid=False, error=str(e))

    logger.info(
        "integration_validated",
        integration_id=integration.id,
        client_id=client.id,
        valid=valid,
        user_id=current_user.id,
    )
    return ValidateResult(valid=True)


@router.post(
    "/{integration_id}/sync",
    response_model=SyncResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
)
async def trigger_sync(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Manually trigger a safety-event sync for this integration."""
    integration = await _get_integration(db, client, integration_id)
    samsara_svc = get_samsara_service()
    encryption_svc = get_encryption_service()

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
        **{k: v for k, v in result.items() if k != "new_events"},
    )

    # Dispatch notifications for newly created events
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

    return {k: v for k, v in result.items() if k != "new_events"}
