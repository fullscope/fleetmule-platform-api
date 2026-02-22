from datetime import datetime
from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    ContractStatus,
    DriverStatus,
    DriverType,
    DrugTestStatus,
    HiringSource,
    LifecycleStage,
    OrientationStatus,
    RoadTestStatus,
)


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
    status: DriverStatus = DriverStatus.active
    driver_type: DriverType = DriverType.company
    notes: Optional[str] = None

    lifecycle_stage: LifecycleStage = LifecycleStage.lead
    recruiter_assigned: Optional[str] = None
    contact_attempts: int = 0
    last_contact_date: Optional[datetime] = None
    application_status: Optional[ApplicationStatus] = None
    drug_test_status: Optional[DrugTestStatus] = None
    orientation_status: Optional[OrientationStatus] = None
    road_test_status: Optional[RoadTestStatus] = None
    contract_status: Optional[ContractStatus] = None
    hired_date: Optional[datetime] = None
    source: Optional[HiringSource] = None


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
    status: Optional[DriverStatus] = None
    driver_type: Optional[DriverType] = None
    notes: Optional[str] = None

    lifecycle_stage: Optional[LifecycleStage] = None
    recruiter_assigned: Optional[str] = None
    contact_attempts: Optional[int] = None
    last_contact_date: Optional[datetime] = None
    application_status: Optional[ApplicationStatus] = None
    application_progress: Optional[int] = None
    drug_test_status: Optional[DrugTestStatus] = None
    orientation_status: Optional[OrientationStatus] = None
    road_test_status: Optional[RoadTestStatus] = None
    contract_status: Optional[ContractStatus] = None
    hired_date: Optional[datetime] = None
    source: Optional[HiringSource] = None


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
    status: DriverStatus
    driver_type: DriverType
    has_password: bool
    notes: Optional[str] = None
    archived_at: Optional[datetime] = None
    archived_reason: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    lifecycle_stage: LifecycleStage
    recruiter_assigned: Optional[str] = None
    contact_attempts: int
    last_contact_date: Optional[datetime] = None

    application_consent_status: Optional[ApplicationConsentStatus] = None
    application_consent_last_sent_at: Optional[datetime] = None
    application_consent_sent_count: int = 0
    application_status: Optional[ApplicationStatus] = None
    application_link_last_sent_at: Optional[datetime] = None
    application_link_sent_count: int = 0
    application_progress: int
    drug_test_status: Optional[DrugTestStatus] = None
    orientation_status: Optional[OrientationStatus] = None
    road_test_status: Optional[RoadTestStatus] = None
    contract_status: Optional[ContractStatus] = None
    hired_date: Optional[datetime] = None
    source: Optional[HiringSource] = None
