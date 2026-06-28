from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import VehicleStatus, VehicleType
from fleetmule_core.services import fleet_service
from pydantic import BaseModel

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    VehicleDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.vehicle import (
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleListItem,
    VehicleRead,
    VehicleUpdate,
)

router = APIRouter()


class ArchiveReason(BaseModel):
    reason: str | None = None


class OdometerUpdate(BaseModel):
    miles: int


class UnassignDriver(BaseModel):
    driver_id: int
    notes: str | None = None


@router.get(
    "/",
    response_model=FleetPage[VehicleListItem],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicles",
)
async def list_vehicles(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    type: VehicleType | None = None,
    status: VehicleStatus | None = None,
    search: str | None = Query(None, max_length=200),
    archived_only: bool = False,
):
    """List all vehicles for a carrier."""
    from fleetmule_core.models.driver import Vehicle

    stmt = await fleet_service.list_vehicles_stmt(
        client_id=client.id,
        type=type,
        status=status,
        search=search,
        archived_only=archived_only,
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Vehicle.created_at,
            "unit_number": Vehicle.unit_number,
            "type": Vehicle.type,
            "status": Vehicle.status,
            "vin": Vehicle.vin,
            "odometer_miles": Vehicle.odometer_miles,
            "archived_at": Vehicle.archived_at,
        },
        default_column=Vehicle.created_at,
    )

    async def transform(items: list) -> list:
        enriched = await fleet_service.enrich_vehicles_with_current_driver_brief(
            db, items
        )
        return [VehicleListItem.model_validate(item) for item in enriched]

    return await paginate(db, stmt, transformer=transform)


@router.post(
    "/",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="create_vehicle",
)
async def create_vehicle(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleCreate,
):
    """Create a new vehicle."""
    try:
        return await fleet_service.create_vehicle(
            db,
            actor=current_user,
            client_id=client.id,
            data=vehicle_in.model_dump(),
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="get_vehicle",
)
async def get_vehicle_detail(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    """Get detailed information for a specific vehicle."""
    response_data = await fleet_service.get_vehicle_with_current_driver(db, vehicle)
    return VehicleRead.model_validate(response_data)


@router.patch(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle",
)
async def update_vehicle(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    vehicle_in: VehicleUpdate,
):
    """Update vehicle details."""
    try:
        data = vehicle_in.model_dump(exclude_unset=True)

        if "is_reviewed" in data:
            if data["is_reviewed"]:
                data["reviewed_at"] = datetime.now(UTC)
                data["reviewed_by"] = current_user.email
            else:
                data["reviewed_at"] = None
                data["reviewed_by"] = None

        return await fleet_service.update_vehicle(
            db,
            actor=current_user,
            vehicle=vehicle,
            data=data,
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{vehicle_id}/archive",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="archive_vehicle",
)
async def archive_vehicle(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: ArchiveReason,
):
    """Archive a vehicle (soft delete)."""
    return await fleet_service.archive_vehicle(
        db,
        actor=current_user,
        vehicle=vehicle,
        reason=data.reason,
    )


@router.post(
    "/{vehicle_id}/restore",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="restore_vehicle",
)
async def restore_vehicle(
    client: ClientDep,
    vehicle_id: int,
    current_user: CurrentUser,
    db: AsyncSessionDep,
):
    """Restore an archived vehicle."""
    try:
        vehicle = await fleet_service.find_vehicle_for_client(db, vehicle_id, client.id)
        return await fleet_service.restore_vehicle(
            db, actor=current_user, vehicle=vehicle
        )
    except DomainNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch(
    "/{vehicle_id}/odometer",
    response_model=VehicleRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle_odometer",
)
async def update_odometer(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: OdometerUpdate,
):
    """Update the current odometer reading for a vehicle."""
    try:
        return await fleet_service.update_odometer(
            db,
            actor=current_user,
            vehicle=vehicle,
            miles=data.miles,
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Driver Assignments


@router.get(
    "/{vehicle_id}/assignments",
    response_model=list[VehicleAssignmentRead],
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicle_assignments",
)
async def list_assignments(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    """List driver assignments for a vehicle."""
    rows = await fleet_service.list_assignments(db, vehicle)
    return [VehicleAssignmentRead.model_validate(r) for r in rows]


@router.post(
    "/{vehicle_id}/assign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="assign_driver_to_vehicle",
)
async def assign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: VehicleAssignmentCreate,
):
    """Assign a driver to a vehicle."""
    try:
        row = await fleet_service.assign_driver(
            db,
            actor=current_user,
            vehicle=vehicle,
            driver_id=data.driver_id,
            role=data.role,
        )
        return VehicleAssignmentRead.model_validate(row)
    except DomainNotFound as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{vehicle_id}/unassign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.assign"))],
    operation_id="unassign_driver_from_vehicle",
)
async def unassign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: UnassignDriver,
):
    """End a driver's assignment to a vehicle."""
    try:
        row = await fleet_service.unassign_driver(
            db,
            actor=current_user,
            vehicle=vehicle,
            driver_id=data.driver_id,
            notes=data.notes,
        )
        return VehicleAssignmentRead.model_validate(row)
    except DomainNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
