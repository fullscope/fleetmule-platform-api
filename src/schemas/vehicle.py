from datetime import datetime

from pydantic import ConfigDict, field_validator
from sqlmodel import SQLModel

from src.db.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    VehicleStatus,
    VehicleType,
)
from src.schemas.driver import DriverRead


class VehicleCreate(SQLModel):
    unit_number: str
    vin: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    type: VehicleType = VehicleType.tractor
    status: VehicleStatus = VehicleStatus.active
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

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> object:
        return v.lower() if isinstance(v, str) else v

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, v: object) -> object:
        return v.lower() if isinstance(v, str) else v


class VehicleUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    unit_number: str | None = None
    vin: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    type: VehicleType | None = None
    status: VehicleStatus | None = None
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

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, v: object) -> object:
        return v.lower() if isinstance(v, str) else v

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, v: object) -> object:
        return v.lower() if isinstance(v, str) else v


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

    current_driver: DriverRead | None = None


class VehicleListResponse(SQLModel):
    items: list[VehicleRead]
    total: int
    offset: int
    limit: int
    has_more: bool


class VehicleAssignmentCreate(SQLModel):
    driver_id: int
    role: AssignmentRole = AssignmentRole.primary


class VehicleAssignmentRead(SQLModel):
    id: int
    vehicle_id: int
    driver_id: int
    client_id: int
    role: AssignmentRole
    status: AssignmentStatus
    start_date: datetime
    end_date: datetime | None = None
    ended_by_user_id: str | None = None
    notes: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    driver_first_name: str | None = None
    driver_last_name: str | None = None
    vehicle_unit_number: str | None = None
