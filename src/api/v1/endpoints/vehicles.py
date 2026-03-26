from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    VehicleDep,
    require_permission,
)
from src.db.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
    VehicleType,
)
from src.db.models.rbac import PERMISSIONS
from src.schemas.vehicle import (
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleListResponse,
    VehicleRead,
    VehicleUpdate,
)

logger = structlog.get_logger()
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
    response_model=VehicleListResponse,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_vehicles(
    client: ClientDep,
    db: AsyncSessionDep,
    type: VehicleType | None = None,
    status: VehicleStatus | None = None,
    search: str | None = None,
    limit: int = Query(default=10, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    stmt = select(Vehicle).where(
        Vehicle.client_id == client.id, Vehicle.archived_at.is_(None)
    )

    if type:
        stmt = stmt.where(Vehicle.type == type)
    if status is not None:
        stmt = stmt.where(Vehicle.status == status)
    if search:
        # Assuming search by unit_number or vin
        stmt = stmt.where(
            (Vehicle.unit_number.ilike(f"%{search}%"))
            | (Vehicle.vin.ilike(f"%{search}%"))
        )

    stmt = stmt.order_by(Vehicle.created_at.desc())
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await db.execute(count_stmt)).scalar_one()

    paginated_stmt = stmt.offset(offset).limit(limit)
    result = await db.execute(paginated_stmt)
    vehicles = result.scalars().all()

    return VehicleListResponse(
        items=vehicles,
        total=total,
        offset=offset,
        limit=limit,
        has_more=(offset + len(vehicles)) < total,
    )


@router.post(
    "/",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_vehicle(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_in: VehicleCreate,
):
    # Check uniqueness of unit_number per client_id
    stmt = select(Vehicle).where(
        Vehicle.client_id == client.id, Vehicle.unit_number == vehicle_in.unit_number
    )
    result = await db.execute(stmt)
    if result.scalar_one_or_none():
        raise HTTPException(
            status_code=400,
            detail=f"Vehicle with unit number '{vehicle_in.unit_number}' already exists.",
        )

    vehicle = Vehicle(client_id=client.id, **vehicle_in.model_dump())
    db.add(vehicle)
    await db.commit()
    await db.refresh(vehicle)
    return vehicle


@router.get(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def get_vehicle_detail(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    # Query current driver
    stmt = (
        select(Driver)
        .join(VehicleAssignment, VehicleAssignment.driver_id == Driver.id)
        .where(
            VehicleAssignment.vehicle_id == vehicle.id,
            VehicleAssignment.status == AssignmentStatus.active,
            VehicleAssignment.role == AssignmentRole.primary,
        )
    )
    result = await db.execute(stmt)
    current_driver = result.scalar_one_or_none()

    # We construct a VehicleRead response manually
    response_data = vehicle.model_dump()
    response_data["current_driver"] = current_driver
    return VehicleRead.model_validate(response_data)


@router.patch(
    "/{vehicle_id}",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_vehicle(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    vehicle_in: VehicleUpdate,
):
    update_data = vehicle_in.model_dump(exclude_unset=True)
    if (
        "unit_number" in update_data
        and update_data["unit_number"] != vehicle.unit_number
    ):
        stmt = select(Vehicle).where(
            Vehicle.client_id == vehicle.client_id,
            Vehicle.unit_number == update_data["unit_number"],
        )
        result = await db.execute(stmt)
        if result.scalar_one_or_none():
            raise HTTPException(
                status_code=400,
                detail=f"Vehicle with unit number '{update_data['unit_number']}' already exists.",
            )

    for key, value in update_data.items():
        setattr(vehicle, key, value)

    db.add(vehicle)
    await db.commit()
    await db.refresh(vehicle)
    return vehicle


@router.post(
    "/{vehicle_id}/archive",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def archive_vehicle(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    data: ArchiveReason,
):
    vehicle.archived_at = datetime.now(UTC)
    vehicle.archived_reason = data.reason
    db.add(vehicle)
    await db.commit()
    await db.refresh(vehicle)
    return vehicle


@router.post(
    "/{vehicle_id}/restore",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def restore_vehicle(
    client: ClientDep,
    vehicle_id: int,
    db: AsyncSessionDep,
):
    vehicle = await Vehicle.find(db, vehicle_id)
    if vehicle is None or vehicle.client_id != client.id:
        raise HTTPException(status_code=404, detail="Vehicle not found")

    vehicle.archived_at = None
    vehicle.archived_reason = None
    db.add(vehicle)
    await db.commit()
    await db.refresh(vehicle)
    return vehicle


@router.patch(
    "/{vehicle_id}/odometer",
    response_model=VehicleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_odometer(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    data: OdometerUpdate,
):
    vehicle.odometer_miles = data.miles
    db.add(vehicle)
    await db.commit()
    await db.refresh(vehicle)
    return vehicle


# Driver Assignments


@router.get(
    "/{vehicle_id}/assignments",
    response_model=list[VehicleAssignmentRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_assignments(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(VehicleAssignment, Driver, Vehicle)
        .join(Driver, VehicleAssignment.driver_id == Driver.id)
        .join(Vehicle, VehicleAssignment.vehicle_id == Vehicle.id)
        .where(VehicleAssignment.vehicle_id == vehicle.id)
        .order_by(VehicleAssignment.start_date.desc())
    )
    result = await db.execute(stmt)

    assignments = []
    for assignment, driver_obj, vehicle_obj in result.all():
        data = assignment.model_dump()
        data["driver_first_name"] = driver_obj.first_name
        data["driver_last_name"] = driver_obj.last_name
        data["vehicle_unit_number"] = vehicle_obj.unit_number
        assignments.append(VehicleAssignmentRead.model_validate(data))

    return assignments


@router.post(
    "/{vehicle_id}/assign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_ASSIGN))],
)
async def assign_driver(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    data: VehicleAssignmentCreate,
):
    driver = await Driver.find(db, data.driver_id)
    if not driver or driver.client_id != vehicle.client_id:
        raise HTTPException(
            status_code=400,
            detail="Driver not found or doesn't belong to the same client.",
        )

    # Check if driver is already assigned to a DIFFERENT vehicle actively
    stmt = (
        select(VehicleAssignment, Vehicle)
        .join(Vehicle, VehicleAssignment.vehicle_id == Vehicle.id)
        .where(
            VehicleAssignment.driver_id == data.driver_id,
            VehicleAssignment.status == AssignmentStatus.active,
            VehicleAssignment.vehicle_id != vehicle.id,
        )
    )
    result = await db.execute(stmt)
    other_assignment = result.first()
    if other_assignment:
        other_vehicle = other_assignment[1]
        raise HTTPException(
            status_code=400,
            detail=f"Driver is already assigned to unit {other_vehicle.unit_number}",
        )

    # End any existing active assignment for the SAME role on THIS vehicle
    stmt = select(VehicleAssignment).where(
        VehicleAssignment.vehicle_id == vehicle.id,
        VehicleAssignment.status == AssignmentStatus.active,
        VehicleAssignment.role == data.role,
    )
    result = await db.execute(stmt)
    existing_assignment = result.scalar_one_or_none()

    if existing_assignment:
        # End it
        existing_assignment.status = AssignmentStatus.ended
        existing_assignment.end_date = datetime.now(UTC)
        db.add(existing_assignment)

    new_assignment = VehicleAssignment(
        vehicle_id=vehicle.id,
        driver_id=data.driver_id,
        client_id=vehicle.client_id,
        role=data.role,
        status=AssignmentStatus.active,
        start_date=datetime.now(UTC),
    )
    db.add(new_assignment)
    await db.commit()
    await db.refresh(new_assignment)

    # Re-fetch with join to populate VehicleAssignmentRead driver names and vehicle number
    stmt = (
        select(VehicleAssignment, Driver, Vehicle)
        .join(Driver, VehicleAssignment.driver_id == Driver.id)
        .join(Vehicle, VehicleAssignment.vehicle_id == Vehicle.id)
        .where(VehicleAssignment.id == new_assignment.id)
    )
    result = await db.execute(stmt)
    row = result.first()

    ret_data = row[0].model_dump()
    ret_data["driver_first_name"] = row[1].first_name
    ret_data["driver_last_name"] = row[1].last_name
    ret_data["vehicle_unit_number"] = row[2].unit_number

    return VehicleAssignmentRead.model_validate(ret_data)


@router.post(
    "/{vehicle_id}/unassign",
    response_model=VehicleAssignmentRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_ASSIGN))],
)
async def unassign_driver(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: UnassignDriver,
):
    stmt = select(VehicleAssignment).where(
        VehicleAssignment.vehicle_id == vehicle.id,
        VehicleAssignment.driver_id == data.driver_id,
        VehicleAssignment.status == AssignmentStatus.active,
    )
    result = await db.execute(stmt)
    assignment = result.scalar_one_or_none()

    if not assignment:
        raise HTTPException(
            status_code=404,
            detail="Active assignment not found.",
        )

    assignment.status = AssignmentStatus.ended
    assignment.end_date = datetime.now(UTC)
    assignment.notes = data.notes
    assignment.ended_by_user_id = str(current_user.id)
    db.add(assignment)
    await db.commit()
    await db.refresh(assignment)

    # Populate read model
    stmt = (
        select(VehicleAssignment, Driver, Vehicle)
        .join(Driver, VehicleAssignment.driver_id == Driver.id)
        .join(Vehicle, VehicleAssignment.vehicle_id == Vehicle.id)
        .where(VehicleAssignment.id == assignment.id)
    )
    result = await db.execute(stmt)
    row = result.first()

    ret_data = row[0].model_dump()
    ret_data["driver_first_name"] = row[1].first_name
    ret_data["driver_last_name"] = row[1].last_name
    ret_data["vehicle_unit_number"] = row[2].unit_number

    return VehicleAssignmentRead.model_validate(ret_data)
