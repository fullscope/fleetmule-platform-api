"""A carrier's ELD tablets and toll transponders, and the unit each is on.

There is no global handler for the service's domain errors, so every call
that can raise one (``get_equipment``, ``create_equipment``,
``update_equipment``) sits inside a ``try`` translating it. ``list_equipment``
and ``delete_equipment`` raise none and are called bare.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fleetmule_core.exceptions import Conflict as DomainConflict
from fleetmule_core.exceptions import NotFound as DomainNotFound
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.vehicle_equipment import VehicleEquipment
from fleetmule_core.schemas.vehicle_equipment import EquipmentTypeField
from fleetmule_core.services import vehicle_equipment_service

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.vehicle_equipment import (
    VehicleEquipmentCreateRequest,
    VehicleEquipmentPage,
    VehicleEquipmentRead,
    VehicleEquipmentUpdate,
)

router = APIRouter()


def _read(equipment: VehicleEquipment, vehicle: Vehicle) -> VehicleEquipmentRead:
    return VehicleEquipmentRead(
        id=equipment.id,
        vehicle_id=equipment.vehicle_id,
        unit_number=vehicle.unit_number,
        vehicle_archived=vehicle.archived_at is not None,
        equipment_type=equipment.equipment_type,
        serial_number=equipment.serial_number,
        imei=equipment.imei,
        is_activated=equipment.is_activated,
        notes=equipment.notes,
        assigned_at=equipment.assigned_at,
        created_at=equipment.created_at,
        updated_at=equipment.updated_at,
    )


def _http(exc: DomainNotFound | DomainConflict) -> HTTPException:
    code = (
        status.HTTP_404_NOT_FOUND
        if isinstance(exc, DomainNotFound)
        else status.HTTP_409_CONFLICT
    )
    return HTTPException(status_code=code, detail=str(exc))


async def _equipment(db, client_id: int, equipment_id: int) -> VehicleEquipment:
    try:
        return await vehicle_equipment_service.get_equipment(
            db, client_id=client_id, equipment_id=equipment_id
        )
    except DomainNotFound as exc:
        raise _http(exc) from None


@router.get(
    "/",
    response_model=VehicleEquipmentPage,
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
    operation_id="list_vehicle_equipment",
    openapi_extra=agent_brief(
        "Lists ELD tablets and toll transponders (PrePass, E-ZPass...) with unit, serial, IMEI; search by unit, serial or IMEI. Winter chains are a vehicle tag.",
        params={
            "equipment_type": "Only this kind of device, e.g. an ELD tablet or a toll transponder type.",
            "limit": "Page size, 1 to 200. Default 50.",
            "offset": "How many matches to skip, for paging. Default 0.",
        },
    ),
)
async def list_vehicle_equipment(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_id: int | None = Query(None, description="Only this unit's devices."),
    equipment_type: Annotated[EquipmentTypeField | None, Query()] = None,
    search: str | None = Query(
        None,
        max_length=100,
        description="Matches unit number, serial number, IMEI and notes.",
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """List the carrier's ELD tablets and toll transponders (PrePass, E-ZPass, others) with the unit each is on. Use `search` for a unit, serial or IMEI ("which truck has transponder 1234?"). `total` counts every match. An `is_activated` that is null or absent means not recorded, not off. Winter chains are not here; they are the vehicle's `has_chains` tag.

    ``vehicle_archived`` marks a device on an archived unit: it is still
    listed, because an archived truck is where devices go missing.
    """
    rows, total = await vehicle_equipment_service.list_equipment(
        db,
        client_id=client.id,
        vehicle_id=vehicle_id,
        equipment_type=equipment_type,
        search=search,
        limit=limit,
        offset=offset,
    )
    return VehicleEquipmentPage(
        items=[_read(e, v) for e, v in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/",
    response_model=VehicleEquipmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="create_vehicle_equipment",
    openapi_extra=agent_action(
        "other",
        brief="Records an ELD tablet or toll transponder on a unit. Sends nothing. A serial/IMEI already on file is refused: move it with update_vehicle_equipment.",
        params={
            "serial_number": "Serial number printed on the device; spaces are removed and letters upper-cased. A different number than the IMEI.",
            "notes": "Free-text note, e.g. 'mounted behind seat'.",
        },
    ),
)
async def create_vehicle_equipment(
    body: VehicleEquipmentCreateRequest,
    client: ClientDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
):
    """Record an ELD tablet or toll transponder on one of the carrier's units. A device already recorded is moved with update_vehicle_equipment, not added again: a serial or IMEI on file is refused with 409 naming the unit and equipment id that hold it.

    Refused with 404 for a unit that is not the carrier's, and 409 for an
    archived unit.
    """
    data = body.model_dump(exclude_unset=True)
    vehicle_id = data.pop("vehicle_id")
    vehicle = await db.get(Vehicle, vehicle_id)
    if vehicle is None or vehicle.client_id != client.id:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail=f"Vehicle {vehicle_id} not found."
        )
    try:
        equipment = await vehicle_equipment_service.create_equipment(
            db, actor=current_user, vehicle=vehicle, data=data
        )
    except (DomainNotFound, DomainConflict) as exc:
        raise _http(exc) from None
    return _read(equipment, vehicle)


@router.patch(
    "/{equipment_id}",
    response_model=VehicleEquipmentRead,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="update_vehicle_equipment",
    openapi_extra=agent_action(
        "other",
        brief="Edits a device record or moves it to another unit via vehicle_id; a move resets activation to unknown unless sent. Removal: delete_vehicle_equipment.",
        params={
            "equipment_id": "Id of the device record; find it with list_vehicle_equipment.",
            "serial_number": "New serial number; spaces are removed and letters upper-cased. Send only to change it.",
            "notes": "New free-text note. Send only to change it.",
        },
    ),
)
async def update_vehicle_equipment(
    equipment_id: int,
    body: VehicleEquipmentUpdate,
    client: ClientDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
):
    """Change a recorded tablet or toll transponder, or move it to another unit with `vehicle_id`. Send only the fields that change. A move records activation as unknown unless `is_activated` is sent with it, since a device is activated for the truck it is on; `is_activated: null` records that nobody knows.

    Refused with 404 for a unit or device that is not the carrier's, and 409
    for a move onto an archived unit or a serial or IMEI already on file.
    """
    equipment = await _equipment(db, client.id, equipment_id)
    try:
        equipment = await vehicle_equipment_service.update_equipment(
            db,
            actor=current_user,
            equipment=equipment,
            data=body.model_dump(exclude_unset=True),
        )
    except (DomainNotFound, DomainConflict) as exc:
        raise _http(exc) from None
    vehicle = await db.get(Vehicle, equipment.vehicle_id)
    return _read(equipment, vehicle)


@router.delete(
    "/{equipment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
    operation_id="delete_vehicle_equipment",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a tablet or toll-transponder record (lost, returned, scrapped). A device moved to another truck: update it instead.",
        params={"equipment_id": "Id of the device record; list_vehicle_equipment."},
    ),
)
async def delete_vehicle_equipment(
    equipment_id: int,
    client: ClientDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
):
    """Delete a tablet or toll transponder record, for a device that is lost, returned or scrapped. A device that moved to another truck is updated with `vehicle_id` instead, which keeps its serial and notes.

    Works on a device whose unit is archived — that is how one is cleaned up.
    """
    equipment = await _equipment(db, client.id, equipment_id)
    await vehicle_equipment_service.delete_equipment(
        db, actor=current_user, equipment=equipment
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
