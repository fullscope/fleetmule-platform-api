from datetime import date, datetime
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
    emergency_contact: Optional[str] = None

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
    emergency_contact: Optional[str] = None

    lifecycle_stage: Optional[LifecycleStage] = None
    recruiter_assigned: Optional[str] = None
    contact_attempts: Optional[int] = None
    last_contact_date: Optional[datetime] = None
    application_status: Optional[ApplicationStatus] = None
    application_progress: Optional[int] = None
    drug_test_status: Optional[DrugTestStatus] = None
    drug_test_notes: Optional[dict] = None
    orientation_status: Optional[OrientationStatus] = None
    orientation_date: Optional[str] = None
    orientation_notes: Optional[dict] = None
    road_test_status: Optional[RoadTestStatus] = None
    road_test_date: Optional[str] = None
    road_test_notes: Optional[dict] = None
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
    emergency_contact: Optional[str] = None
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
    application_consent_last_sent_via: Optional[str] = None
    application_status: Optional[ApplicationStatus] = None
    application_link_last_sent_at: Optional[datetime] = None
    application_link_sent_count: int = 0
    application_link_last_sent_via: Optional[str] = None
    application_progress: int
    application_token: Optional[str] = None
    drug_test_status: Optional[DrugTestStatus] = None
    drug_test_notes: Optional[dict] = None
    orientation_status: Optional[OrientationStatus] = None
    orientation_date: Optional[str] = None
    orientation_notes: Optional[dict] = None
    road_test_status: Optional[RoadTestStatus] = None
    road_test_date: Optional[str] = None
    road_test_notes: Optional[dict] = None
    contract_status: Optional[ContractStatus] = None
    hired_date: Optional[datetime] = None
    source: Optional[HiringSource] = None

    # Checkr screening (background check)
    checkr_candidate_id: Optional[str] = None
    checkr_report_id: Optional[str] = None
    checkr_mvr_status: Optional[str] = None    # legacy field — use mvr_status instead
    checkr_mvr_result: Optional[str] = None    # legacy field — use mvr_result instead
    checkr_background_status: Optional[str] = None
    checkr_background_result: Optional[str] = None
    checkr_ordered_at: Optional[datetime] = None

    # Provider-agnostic MVR screening
    mvr_provider: Optional[str] = None
    mvr_order_id: Optional[str] = None
    mvr_applicant_id: Optional[str] = None
    mvr_status: Optional[str] = None
    mvr_result: Optional[str] = None
    mvr_ordered_at: Optional[datetime] = None
    mvr_completed_at: Optional[datetime] = None
    mvr_report_url: Optional[str] = None

    # FMCSA Clearinghouse
    clearinghouse_status: Optional[str] = None
    clearinghouse_queried_at: Optional[datetime] = None

    # CDL review
    cdl_review_status: Optional[str] = None
    cdl_review_notes: Optional[str] = None

    # PSP (Pre-Employment Screening Program)
    psp_provider: Optional[str] = None
    psp_order_id: Optional[str] = None
    psp_status: Optional[str] = None
    psp_result: Optional[str] = None
    psp_ordered_at: Optional[datetime] = None
    psp_completed_at: Optional[datetime] = None
    psp_report_url: Optional[str] = None
    psp_inspection_count: Optional[int] = None
    psp_violation_count: Optional[int] = None
    psp_crash_count: Optional[int] = None
    psp_oos_rate: Optional[float] = None


class DriverListResponse(SQLModel):
    items: list[DriverRead]
    total: int
    offset: int
    limit: int
    has_more: bool


class DriverTerminateRequest(SQLModel):
    termination_date: date
    reason: str | None = None
    send_insurance_email: bool = False


class CDLScanResult(SQLModel):
    """Response schema for CDL scan/extraction endpoint."""

    first_name: str | None = None
    middle_name: str | None = None
    last_name: str | None = None
    date_of_birth: str | None = None
    license_number: str | None = None
    license_state: str | None = None
    license_class: str | None = None
    license_expiry: str | None = None
    endorsements: list[str] = []
    confidence_score: float = 0.0
    document_type: str = "CDL"
    quality_issues: list[str] = []
    is_limited_term: bool = False
