from datetime import datetime
from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel


class DriverCreate(SQLModel):
    first_name: str
    last_name: str
    middle_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    license_number: Optional[str] = None
    license_state: Optional[str] = None
    license_class: Optional[str] = None
    license_expiry: Optional[datetime] = None
    date_of_birth: Optional[datetime] = None
    date_of_hire: Optional[datetime] = None
    status: str = "Active"
    driver_type: str = "company"
    notes: Optional[str] = None


class DriverUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    first_name: Optional[str] = None
    last_name: Optional[str] = None
    middle_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    license_number: Optional[str] = None
    license_state: Optional[str] = None
    license_class: Optional[str] = None
    license_expiry: Optional[datetime] = None
    date_of_birth: Optional[datetime] = None
    date_of_hire: Optional[datetime] = None
    status: Optional[str] = None
    driver_type: Optional[str] = None
    notes: Optional[str] = None


class DriverRead(SQLModel):
    id: int
    client_id: int
    first_name: str
    last_name: str
    middle_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    license_number: Optional[str] = None
    license_state: Optional[str] = None
    license_class: Optional[str] = None
    license_expiry: Optional[datetime] = None
    date_of_birth: Optional[datetime] = None
    date_of_hire: Optional[datetime] = None
    status: str
    driver_type: str
    has_password: bool
    notes: Optional[str] = None
    archived_at: Optional[datetime] = None
    archived_reason: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
