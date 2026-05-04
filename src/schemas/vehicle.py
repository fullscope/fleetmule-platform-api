"""Vehicle schemas — Create/Update/Assignment re-exported from core."""

from datetime import datetime

from fleetmule_core.models.driver import VehicleStatus, VehicleType
from fleetmule_core.schemas.vehicle import (  # noqa: F401
    VehicleAssignmentCreate,
    VehicleAssignmentRead,
    VehicleCreate,
    VehicleUpdate,
)
from sqlmodel import SQLModel

from src.schemas.driver import DriverRead


class VehicleRead(SQLModel):
    id: int
    client_id: int
    unit_number: str
    vin: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    type: VehicleType
    status: VehicleStatus
    color: str | None = None
    engine_type: str | None = None
    body_class: str | None = None
    gvwr: str | None = None
    odometer_miles: int | None = None
    registration_expiry: datetime | None = None
    inspection_expiry: datetime | None = None
    registered_address: str | None = None
    notes: str | None = None
    linked_trailer_id: int | None = None

    created_at: datetime | None = None
    updated_at: datetime | None = None
    archived_at: datetime | None = None
    archived_reason: str | None = None
    moved_to_active_at: datetime | None = None

    is_reviewed: bool = False
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None

    current_driver: DriverRead | None = None
