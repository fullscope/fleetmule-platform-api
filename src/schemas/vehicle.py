from datetime import datetime
from typing import Optional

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
    vin: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    license_plate: Optional[str] = None
    license_plate_state: Optional[str] = None
    type: VehicleType = VehicleType.tractor
    status: VehicleStatus = VehicleStatus.active
    color: Optional[str] = None
    engine_type: Optional[str] = None
    body_class: Optional[str] = None
    gvwr: Optional[str] = None
    odometer_miles: Optional[int] = None
    registration_expiry: Optional[datetime] = None
    inspection_expiry: Optional[datetime] = None
    registered_address: Optional[str] = None
    notes: Optional[str] = None
    linked_trailer_id: Optional[int] = None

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

    unit_number: Optional[str] = None
    vin: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    license_plate: Optional[str] = None
    license_plate_state: Optional[str] = None
    type: Optional[VehicleType] = None
    status: Optional[VehicleStatus] = None
    color: Optional[str] = None
    engine_type: Optional[str] = None
    body_class: Optional[str] = None
    gvwr: Optional[str] = None
    odometer_miles: Optional[int] = None
    registration_expiry: Optional[datetime] = None
    inspection_expiry: Optional[datetime] = None
    registered_address: Optional[str] = None
    notes: Optional[str] = None
    linked_trailer_id: Optional[int] = None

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
    vin: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    license_plate: Optional[str] = None
    license_plate_state: Optional[str] = None
    type: VehicleType
    status: VehicleStatus
    color: Optional[str] = None
    engine_type: Optional[str] = None
    body_class: Optional[str] = None
    gvwr: Optional[str] = None
    odometer_miles: Optional[int] = None
    registration_expiry: Optional[datetime] = None
    inspection_expiry: Optional[datetime] = None
    registered_address: Optional[str] = None
    notes: Optional[str] = None
    linked_trailer_id: Optional[int] = None

    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    archived_at: Optional[datetime] = None
    archived_reason: Optional[str] = None

    current_driver: Optional[DriverRead] = None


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
    end_date: Optional[datetime] = None
    ended_by_user_id: Optional[str] = None
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    driver_first_name: Optional[str] = None
    driver_last_name: Optional[str] = None
    vehicle_unit_number: Optional[str] = None
