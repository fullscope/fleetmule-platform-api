from datetime import datetime
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class DriverBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    first_name: str = Field(nullable=False, max_length=100)
    last_name: str = Field(nullable=False, max_length=100)
    middle_name: Optional[str] = Field(default=None, max_length=100)
    email: Optional[str] = Field(default=None, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=50)
    license_number: Optional[str] = Field(default=None, max_length=50)
    license_state: Optional[str] = Field(default=None, max_length=5)
    license_class: Optional[str] = Field(default=None, max_length=10)
    license_expiry: Optional[datetime] = Field(default=None)
    date_of_birth: Optional[datetime] = Field(default=None)
    date_of_hire: Optional[datetime] = Field(default=None)
    status: str = Field(default="Active", max_length=20)
    driver_type: str = Field(
        default="company", max_length=20
    )  # company, owner_operator, lease
    has_password: bool = Field(default=False)
    notes: Optional[str] = Field(default=None)


class Driver(DriverBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "drivers"

    id: Optional[int] = Field(default=None, primary_key=True)
    hashed_password: Optional[str] = Field(default=None)
    password_reset_token: Optional[str] = Field(default=None)
    password_reset_expiry: Optional[datetime] = Field(default=None)
    last_login_at: Optional[datetime] = Field(default=None)
    archived_at: Optional[datetime] = Field(default=None)
    archived_reason: Optional[str] = Field(default=None)


# ---------- Vehicle ----------


class VehicleBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    unit_number: str = Field(nullable=False, max_length=50)
    vin: Optional[str] = Field(default=None, max_length=17)
    make: Optional[str] = Field(default=None, max_length=50)
    model: Optional[str] = Field(default=None, max_length=50)
    year: Optional[int] = Field(default=None)
    license_plate: Optional[str] = Field(default=None, max_length=20)
    license_plate_state: Optional[str] = Field(default=None, max_length=5)
    type: str = Field(default="tractor", max_length=20)  # tractor, trailer
    status: str = Field(default="Active", max_length=20)


class Vehicle(VehicleBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "vehicles"

    id: Optional[int] = Field(default=None, primary_key=True)
