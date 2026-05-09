"""Portal interaction endpoints for permit management.

Handles portal metadata, carrier permit configs, and portal action dispatching.
Existing permit CRUD lives in permits.py — this file handles portal-specific
interactions only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fleetmule_core.integrations.permits.registry import (
    PORTAL_REGISTRY,
    PortalCapability,
    get_portal,
    has_capability,
)
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.permit import PermitType
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.deps.rbac import require_carrier_permission
from src.schemas.permit import (
    AddVehicleToPortalRequest,
    CarrierPermitConfigCreate,
    CarrierPermitConfigRead,
    CarrierPermitConfigUpdate,
    PortalInfoRead,
    PortalVehicleRead,
    RemoveVehicleFromPortalRequest,
    SyncResultRead,
)

router = APIRouter()
logger = structlog.get_logger(__name__)


# ── Portal metadata (no Celery, no DB) ────────────────────────────────────────


@router.get(
    "/portals",
    response_model=list[PortalInfoRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
)
async def list_portals(current_user: CurrentUser) -> Any:
    """List all portals with their capabilities from the registry."""
    return [
        PortalInfoRead(
            name=info.name,
            permit_type=info.permit_type,
            capabilities=[cap.value for cap in info.capabilities],
            access_mode=info.access_mode,
            cost_model=info.cost_model,
            renewal_days=info.renewal_days,
            investigated=info.investigated,
        )
        for info in PORTAL_REGISTRY.values()
    ]


@router.get(
    "/portals/{permit_type}/capabilities",
    response_model=PortalInfoRead,
    dependencies=[Depends(require_carrier_permission("permits.view"))],
)
async def get_portal_capabilities(
    permit_type: PermitType,
    current_user: CurrentUser,
) -> Any:
    """Get capabilities for a specific portal."""
    try:
        info = get_portal(permit_type)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No portal registered for permit type '{permit_type}'",
        ) from exc
    return PortalInfoRead(
        name=info.name,
        permit_type=info.permit_type,
        capabilities=[cap.value for cap in info.capabilities],
        access_mode=info.access_mode,
        cost_model=info.cost_model,
        renewal_days=info.renewal_days,
        investigated=info.investigated,
    )


# ── Carrier permit config CRUD ─────────────────────────────────────────────────


@router.get(
    "/config",
    response_model=list[CarrierPermitConfigRead],
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
)
async def list_permit_configs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List all permit configs for this carrier."""
    stmt = select(CarrierPermitConfig).where(CarrierPermitConfig.client_id == client.id)
    result = await db.execute(stmt)
    return list(result.scalars().all())


@router.post(
    "/config",
    response_model=CarrierPermitConfigRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
)
async def create_permit_config(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    config_in: CarrierPermitConfigCreate,
) -> Any:
    """Create a new carrier permit config.

    Enforces the unique constraint on (client_id, permit_type) and returns
    HTTP 409 on duplicate.
    """
    config = CarrierPermitConfig(
        client_id=client.id,
        **config_in.model_dump(),
    )
    try:
        await config.save(db)
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"A permit config for permit_type='{config_in.permit_type}' "
                "already exists for this carrier."
            ),
        ) from exc
    logger.info(
        "carrier_permit_config_created",
        config_id=config.id,
        client_id=client.id,
        permit_type=config.permit_type,
        user_id=current_user.id,
    )
    return config


@router.patch(
    "/config/{config_id}",
    response_model=CarrierPermitConfigRead,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
)
async def update_permit_config(
    config_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    config_in: CarrierPermitConfigUpdate,
) -> Any:
    """Partially update a carrier permit config."""
    config = await CarrierPermitConfig.find(db, config_id)
    if not config or config.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Permit config not found",
        )
    update_data = config_in.model_dump(exclude_unset=True)

    # Validate that the new credential_id belongs to this carrier
    if "credential_id" in update_data and update_data["credential_id"] is not None:
        from fleetmule_core.models.credential import ClientCredential

        cred = await db.get(ClientCredential, update_data["credential_id"])
        if not cred or cred.client_id != client.id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Credential not found or does not belong to this carrier.",
            )

    for field, value in update_data.items():
        setattr(config, field, value)
    await config.save(db)
    logger.info(
        "carrier_permit_config_updated",
        config_id=config.id,
        client_id=client.id,
        user_id=current_user.id,
        fields_updated=list(update_data.keys()),
    )
    return config


# ── Portal action endpoints (Celery dispatch) ──────────────────────────────────


@router.post(
    "/portal/sync",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
)
async def trigger_sync(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Trigger a full inventory sync between the portal and local DB.

    Returns HTTP 202 immediately; the sync runs asynchronously via Celery.
    Returns HTTP 404 if the portal does not support SYNC_INVENTORY.
    """
    if not has_capability(permit_type, PortalCapability.SYNC_INVENTORY):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support inventory sync"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.sync_permit_inventory",
        args=[client.id, permit_type.value, current_user.id],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_sync_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Sync started",
    )


@router.get(
    "/portal/inventory",
    response_model=list[PortalVehicleRead],
    dependencies=[Depends(require_carrier_permission("permits.view"))],
)
async def get_portal_inventory(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Fetch the live vehicle list from the portal.

    This is a synchronous call — it connects to the portal and returns its
    current vehicle inventory.  For portals that require browser login, this
    will be slow (or fail without valid credentials).

    Returns HTTP 404 if the portal does not support LIST_VEHICLES.
    """
    if not has_capability(permit_type, PortalCapability.LIST_VEHICLES):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support vehicle listing"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    # Load config + credential
    config, credential = await _load_config_and_credential(db, client.id, permit_type)
    portal_client = _instantiate_portal_client(permit_type, credential, config)

    await portal_client.ensure_session()
    raw_vehicles = await portal_client.list_vehicles()

    return [
        PortalVehicleRead(
            vin=v.get("VIN"),
            unit_number=v.get("UnitNumber"),
            plate_number=v.get("PlateNumber"),
            registered_state=v.get("RegisteredState"),
            model_year=v.get("ModelYear"),
            make=v.get("MakeDescription"),
            combined_gross_weight=v.get("CombinedGrossWeight"),
            activity_date=v.get("ActivityDate"),
            portal_guid=v.get("Guid"),
        )
        for v in raw_vehicles
    ]


@router.post(
    "/portal/add-vehicle",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
)
async def add_vehicle_to_portal(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: AddVehicleToPortalRequest,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Add a vehicle to the portal inventory (async via Celery).

    Returns HTTP 202 immediately; the add operation runs asynchronously.
    Returns HTTP 404 if the portal does not support ADD_VEHICLE.
    """
    if not has_capability(permit_type, PortalCapability.ADD_VEHICLE):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support adding vehicles"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.add_vehicle_to_portal",
        args=[
            client.id,
            permit_type.value,
            request_body.vehicle_id,
            current_user.id,
            request_body.model_dump(exclude_unset=True),
        ],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_add_vehicle_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        vehicle_id=request_body.vehicle_id,
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Add vehicle task dispatched",
    )


@router.post(
    "/portal/remove-vehicle",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.manage"))],
)
async def remove_vehicle_from_portal(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    request_body: RemoveVehicleFromPortalRequest,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Remove a vehicle from the portal inventory (async via Celery).

    Returns HTTP 202 immediately; the remove operation runs asynchronously.
    Returns HTTP 404 if the portal does not support REMOVE_VEHICLE.
    """
    if not has_capability(permit_type, PortalCapability.REMOVE_VEHICLE):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support removing vehicles"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.remove_vehicle_from_portal",
        args=[
            client.id,
            permit_type.value,
            request_body.vin,
            request_body.portal_vehicle_guid,
            current_user.id,
        ],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_remove_vehicle_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        vin=request_body.vin,
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Remove vehicle task dispatched",
    )


@router.get(
    "/portal/export/csv",
    dependencies=[Depends(require_carrier_permission("permits.view"))],
)
async def export_portal_csv(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Response:
    """Download the vehicle inventory as CSV from the portal.

    Returns HTTP 404 if the portal does not support EXPORT_CSV.
    """
    if not has_capability(permit_type, PortalCapability.EXPORT_CSV):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support CSV export"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    config, credential = await _load_config_and_credential(db, client.id, permit_type)
    portal_client = _instantiate_portal_client(permit_type, credential, config)

    await portal_client.ensure_session()
    csv_bytes = await portal_client.export_csv()

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f"attachment; filename=vehicles_{permit_type.value}.csv"
            )
        },
    )


@router.get(
    "/portal/export/pdf",
    dependencies=[Depends(require_carrier_permission("permits.view"))],
)
async def export_portal_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Response:
    """Download the vehicle inventory as PDF from the portal.

    Returns HTTP 404 if the portal does not support EXPORT_PDF.
    """
    if not has_capability(permit_type, PortalCapability.EXPORT_PDF):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support PDF export"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    config, credential = await _load_config_and_credential(db, client.id, permit_type)
    portal_client = _instantiate_portal_client(permit_type, credential, config)

    await portal_client.ensure_session()
    pdf_bytes = await portal_client.export_pdf()

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f"attachment; filename=vehicles_{permit_type.value}.pdf"
            )
        },
    )


@router.post(
    "/portal/credentials/verify",
    response_model=SyncResultRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
)
async def verify_portal_credentials(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    permit_type: PermitType = PermitType.kentucky,
) -> Any:
    """Test portal credentials by dispatching a verification task.

    Returns HTTP 202 immediately; verification runs asynchronously.
    Returns HTTP 404 if the portal does not support AUTHENTICATE.
    """
    if not has_capability(permit_type, PortalCapability.AUTHENTICATE):
        info = get_portal(permit_type)
        detail = f"{info.name} does not support credential verification"
        if not info.investigated:
            detail += " (portal not yet investigated)"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

    from src.workers.celery_app import app as celery_app

    task = celery_app.send_task(
        "src.workers.tasks.permit_sync.verify_portal_credentials",
        args=[client.id, permit_type.value, current_user.id],
        queue="permits",
    )
    task_id = task.id if task is not None else "mock"
    logger.info(
        "permit_credential_verify_dispatched",
        client_id=client.id,
        permit_type=permit_type,
        task_id=task_id,
        user_id=current_user.id,
    )
    return SyncResultRead(
        task_id=task_id,
        status="dispatched",
        message="Credential verification started",
    )


# ── Private helpers ────────────────────────────────────────────────────────────


async def _load_config_and_credential(
    db: AsyncSession, client_id: int, permit_type: PermitType
):
    """Load the active CarrierPermitConfig and its linked credential.

    Raises HTTP 404/422 when config or credential is missing.
    """
    from fleetmule_core.models.credential import ClientCredential

    stmt = select(CarrierPermitConfig).where(
        CarrierPermitConfig.client_id == client_id,
        CarrierPermitConfig.permit_type == permit_type,
        CarrierPermitConfig.is_active == True,  # noqa: E712
    )
    result = await db.execute(stmt)
    config = result.scalars().first()
    if not config:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"No active permit config found for permit_type='{permit_type}'. "
                "Create one via POST /config first."
            ),
        )
    if not config.credential_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Permit config has no linked credential. "
                "Set credential_id via PATCH /config/{config_id}."
            ),
        )
    credential = await db.get(ClientCredential, config.credential_id)
    if not credential or credential.client_id != client_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Linked credential not found.",
        )
    return config, credential


def _instantiate_portal_client(permit_type: PermitType, credential, config):
    """Instantiate the correct portal client for the given permit type."""
    from fleetmule_core.integrations.permits.kentucky import KentuckyKYUClient

    if permit_type == PermitType.kentucky:
        return KentuckyKYUClient(
            username=credential.username,
            password=credential.password,
            config_data=config.config_data or {},
        )
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"No HTTP portal client implemented for permit_type='{permit_type}'",
    )
