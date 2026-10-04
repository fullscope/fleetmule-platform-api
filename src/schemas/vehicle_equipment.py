"""Request and response shapes for a truck's devices."""

from datetime import datetime

from fleetmule_core.schemas.vehicle_equipment import (
    VehicleEquipmentCreate,
    VehicleEquipmentUpdate,
)
from sqlmodel import Field, SQLModel

__all__ = [
    "VehicleEquipmentCreateRequest",
    "VehicleEquipmentPage",
    "VehicleEquipmentRead",
    "VehicleEquipmentUpdate",
]


class VehicleEquipmentCreateRequest(VehicleEquipmentCreate):
    """Unknown fields are refused, as on the base: see its module docstring."""

    vehicle_id: int = Field(description="The unit the device is on.")


class VehicleEquipmentRead(SQLModel):
    id: int
    vehicle_id: int
    unit_number: str
    # Devices on archived units are listed — an archived truck is where one
    # goes missing — and this is how a reader tells them apart.
    vehicle_archived: bool
    # ``str``, not the core ``Literal``: a newer release may have written a kind
    # this one does not know, and one unknown row must not fail the page.
    equipment_type: str
    serial_number: str | None = None
    imei: str | None = None
    is_activated: bool | None = None
    notes: str | None = None
    assigned_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class VehicleEquipmentPage(SQLModel):
    items: list[VehicleEquipmentRead]
    total: int
    limit: int
    offset: int
