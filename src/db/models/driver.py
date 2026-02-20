from datetime import datetime
from enum import Enum
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class DriverStatus(str, Enum):
    active = "active"
    inactive = "inactive"
    terminated = "terminated"


class DriverType(str, Enum):
    company = "company"
    owner_operator = "owner_operator"
    lease = "lease"


class LifecycleStage(str, Enum):
    lead = "lead"
    screening = "screening"
    background_check = "background_check"
    offer = "offer"
    onboarding = "onboarding"
    active = "active"
    inactive = "inactive"
    terminated = "terminated"


class ApplicationConsentStatus(str, Enum):
    link_sent = "link_sent"
    submitted = "submitted"


class ApplicationStatus(str, Enum):
    not_started = "not_started"
    in_progress = "in_progress"
    submitted = "submitted"
    approved = "approved"


class HiringSource(str, Enum):
    referral = "referral"
    job_board = "job_board"
    walk_in = "walk_in"
    other = "other"


class VehicleType(str, Enum):
    tractor = "tractor"
    trailer = "trailer"


class VehicleStatus(str, Enum):
    active = "active"
    inactive = "inactive"
    maintenance = "maintenance"


class DrugTestStatus(str, Enum):
    pending = "pending"
    scheduled = "scheduled"
    passed = "passed"
    failed = "failed"


class OrientationStatus(str, Enum):
    pending = "pending"
    scheduled = "scheduled"
    completed = "completed"
    no_show = "no_show"


class RoadTestStatus(str, Enum):
    pending = "pending"
    scheduled = "scheduled"
    passed = "passed"
    failed = "failed"


class ContractStatus(str, Enum):
    pending = "pending"
    sent = "sent"
    signed = "signed"
    rejected = "rejected"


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
    status: DriverStatus = Field(default=DriverStatus.active)
    driver_type: DriverType = Field(default=DriverType.company)
    has_password: bool = Field(default=False)
    notes: Optional[str] = Field(default=None)

    # Lifecycle
    lifecycle_stage: LifecycleStage = Field(default=LifecycleStage.lead)
    # lead, screening, background_check, offer, onboarding, active, inactive, terminated

    # Hiring pipeline tracking (nullable, only used pre-hire)
    recruiter_assigned: Optional[str] = None
    contact_attempts: int = Field(default=0)
    last_contact_date: Optional[datetime] = None

    application_consent_status: Optional[ApplicationConsentStatus] = None
    application_status: Optional[ApplicationStatus] = None
    application_token: Optional[str] = Field(default=None, unique=True, index=True)
    application_progress: int = Field(default=0)  # 0-100
    drug_test_status: Optional[DrugTestStatus] = None
    orientation_status: Optional[OrientationStatus] = None
    road_test_status: Optional[RoadTestStatus] = None
    contract_status: Optional[ContractStatus] = None
    hired_date: Optional[datetime] = None
    source: Optional[HiringSource] = None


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
    type: VehicleType = Field(default=VehicleType.tractor)
    status: VehicleStatus = Field(default=VehicleStatus.active)


class Vehicle(VehicleBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "vehicles"

    id: Optional[int] = Field(default=None, primary_key=True)
