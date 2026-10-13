"""Driver-mapping endpoints for a carrier integration (Samsara ↔ FleetMule)."""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
from fleetmule_core.models.carrier_integration import TelematicsProvider
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.telematics_driver_mapping import TelematicsDriverMapping
from fleetmule_core.services import safety_event_service
from sqlalchemy.exc import IntegrityError
from sqlmodel import and_, select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.endpoints.integrations import _get_integration
from src.deps.rbac import require_carrier_permission
from src.schemas.safety_event import (
    AutoMatchResult,
    DriverMappingCreate,
    DriverMappingRead,
)

router = APIRouter()
logger = structlog.get_logger(__name__)


@router.get(
    "/",
    response_model=list[DriverMappingRead],
    dependencies=[Depends(require_carrier_permission("integrations.view"))],
    operation_id="list_driver_mappings",
    openapi_extra=agent_brief(
        "Lists the links between this integration's telematics drivers and Fleetmule drivers. Read-only. To match unlinked ones use auto_match_drivers.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
)
async def list_driver_mappings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """List all driver mappings for this integration."""
    await _get_integration(db, client, integration_id)

    result = await db.exec(
        select(TelematicsDriverMapping).where(
            TelematicsDriverMapping.integration_id == integration_id
        )
    )
    return list(result.all())


@router.post(
    "/",
    response_model=DriverMappingRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="create_driver_mapping",
    openapi_extra=agent_action(
        "link_record",
        brief="Manually links one telematics driver to a Fleetmule driver so their safety events attach to them. Sends nothing; delete_driver_mapping undoes it.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
            "driver_id": "Id of the Fleetmule driver (not a candidate) who owns this telematics driver; find it with list_drivers.",
            "external_driver_id": "The driver's id inside the telematics system (Samsara or Motive), as text. Must not already be mapped on this integration (409).",
            "external_driver_name": "The driver's name as the telematics system shows it. Optional, for display only.",
        },
    ),
)
async def create_driver_mapping(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
    mapping_in: DriverMappingCreate,
) -> Any:
    """Create a manual driver mapping."""
    await _get_integration(db, client, integration_id)

    # Validate driver belongs to this carrier (tenant isolation).
    driver_result = await db.exec(
        select(Driver).where(
            Driver.id == mapping_in.driver_id,
            Driver.client_id == client.id,
        )
    )
    if driver_result.first() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Driver not found",
        )

    mapping = TelematicsDriverMapping(
        integration_id=integration_id,
        driver_id=mapping_in.driver_id,
        external_driver_id=mapping_in.external_driver_id,
        external_driver_name=mapping_in.external_driver_name,
        match_method="manual",
        matched_at=datetime.now(UTC),
        matched_by_user_id=current_user.id,
    )
    try:
        await mapping.save(db)
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Mapping for external driver '{mapping_in.external_driver_id}' already exists",
        ) from None
    logger.info(
        "driver_mapping_created",
        mapping_id=mapping.id,
        integration_id=integration_id,
        client_id=client.id,
        user_id=current_user.id,
    )
    return mapping


@router.delete(
    "/{mapping_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="delete_driver_mapping",
    openapi_extra=agent_action(
        "link_record",
        brief="Deletes the link between a telematics driver and a Fleetmule driver; that driver's data stops matching. Re-create to undo.",
        params={
            "integration_id": "Id of the integration; list_integrations.",
            "mapping_id": "Id of the driver mapping on that integration.",
        },
    ),
)
async def delete_driver_mapping(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
    mapping_id: int,
) -> None:
    """Delete a driver mapping."""
    await _get_integration(db, client, integration_id)

    result = await db.exec(
        select(TelematicsDriverMapping).where(
            and_(
                TelematicsDriverMapping.id == mapping_id,
                TelematicsDriverMapping.integration_id == integration_id,
            )
        )
    )
    mapping = result.first()
    if mapping is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Driver mapping not found",
        )
    await mapping.delete(db)
    logger.info(
        "driver_mapping_deleted",
        mapping_id=mapping_id,
        integration_id=integration_id,
        client_id=client.id,
        user_id=current_user.id,
    )


@router.post(
    "/auto-match",
    response_model=AutoMatchResult,
    dependencies=[Depends(require_carrier_permission("integrations.manage"))],
    operation_id="auto_match_drivers",
    openapi_extra=agent_action(
        "link_record",
        brief="Pulls the telematics driver list and links drivers to Fleetmule drivers by license number or name; back-fills their past events. Sends nothing.",
        params={
            "integration_id": "Id of the telematics integration (Samsara, Motive, ...); find it with list_integrations.",
        },
    ),
)
async def auto_match_drivers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    integration_id: int,
) -> Any:
    """Auto-match telematics drivers to FleetMule drivers by license/name."""
    integration = await _get_integration(db, client, integration_id)
    encryption_svc = get_encryption_service()

    if integration.provider == TelematicsProvider.motive:
        # Motive authenticates with a short-lived OAuth token, not the stored
        # static token, so it needs its own adapter. Sharing the Samsara
        # service here would call the Samsara API with a Motive credential.
        from fleetmule_core.integrations.motive.motive_service import MotiveAuthError
        from fleetmule_core.services import motive_driver_sync_service

        from src.api.v1.endpoints.integrations import _motive_access_token
        from src.services.motive_compat import get_motive_service

        try:
            access_token = await _motive_access_token(db, integration, encryption_svc)
        except MotiveAuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "Motive authorization has expired or was revoked — "
                    "reconnect the integration."
                ),
            ) from exc

        result = await motive_driver_sync_service.sync_motive_drivers(
            db,
            integration,
            get_motive_service(),
            encryption_svc,
            access_token=access_token,
        )
    else:
        result = await safety_event_service.auto_match_drivers(
            db,
            integration,
            get_samsara_service(),
            encryption_svc,
        )
    # Both services flush and leave committing to the caller, and the request
    # session never commits on its own: without this the mappings and the
    # event back-fill the response just reported were rolled back on close.
    await db.commit()
    logger.info(
        "driver_auto_match_triggered",
        integration_id=integration_id,
        client_id=client.id,
        user_id=current_user.id,
        matched=result["matched"],
        unmatched=result["unmatched"],
    )
    return result
