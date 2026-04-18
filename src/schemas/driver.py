from datetime import date, datetime

from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    ClearinghouseQueryType,
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    ContractStatus,
    DriverStatus,
    DriverType,
    DrugTestStatus,
    HiringSource,
    LifecycleStage,
    OrientationStatus,
    RoadTestStatus,
)
from pydantic import ConfigDict
from sqlmodel import SQLModel


class DriverCreate(SQLModel):
    first_name: str
    last_name: str
    middle_name: str | None = None
    email: str | None = None
    phone: str | None = None
    license_number: str | None = None
    license_state: str | None = None
    license_class: str | None = None
    license_expiry: datetime | None = None
    date_of_birth: date | None = None
    date_of_hire: datetime | None = None
    status: DriverStatus = DriverStatus.active
    driver_type: DriverType = DriverType.company
    notes: str | None = None
    emergency_contact: str | None = None

    lifecycle_stage: LifecycleStage = LifecycleStage.lead
    recruiter_assigned: str | None = None
    contact_attempts: int = 0
    last_contact_date: datetime | None = None
    application_status: ApplicationStatus | None = None
    drug_test_status: DrugTestStatus | None = None
    orientation_status: OrientationStatus | None = None
    road_test_status: RoadTestStatus | None = None
    contract_status: ContractStatus | None = None
    hired_date: datetime | None = None
    source: HiringSource | None = None


class DriverUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    first_name: str | None = None
    last_name: str | None = None
    middle_name: str | None = None
    email: str | None = None
    phone: str | None = None
    license_number: str | None = None
    license_state: str | None = None
    license_class: str | None = None
    license_expiry: datetime | None = None
    date_of_birth: date | None = None
    date_of_hire: datetime | None = None
    status: DriverStatus | None = None
    driver_type: DriverType | None = None
    notes: str | None = None
    emergency_contact: str | None = None

    lifecycle_stage: LifecycleStage | None = None
    recruiter_assigned: str | None = None
    contact_attempts: int | None = None
    last_contact_date: datetime | None = None
    application_status: ApplicationStatus | None = None
    application_progress: int | None = None
    drug_test_status: DrugTestStatus | None = None
    drug_test_notes: dict | None = None
    orientation_status: OrientationStatus | None = None
    orientation_date: str | None = None
    orientation_notes: dict | None = None
    road_test_status: RoadTestStatus | None = None
    road_test_date: str | None = None
    road_test_notes: dict | None = None
    contract_status: ContractStatus | None = None
    hired_date: datetime | None = None
    source: HiringSource | None = None


class DriverRead(SQLModel):
    id: int
    client_id: int
    first_name: str
    last_name: str
    middle_name: str | None = None
    email: str | None = None
    phone: str | None = None
    license_number: str | None = None
    license_state: str | None = None
    license_class: str | None = None
    license_expiry: datetime | None = None
    date_of_birth: date | None = None
    date_of_hire: datetime | None = None
    status: DriverStatus
    driver_type: DriverType
    has_password: bool
    notes: str | None = None
    emergency_contact: str | None = None
    archived_at: datetime | None = None
    archived_reason: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    lifecycle_stage: LifecycleStage
    recruiter_assigned: str | None = None
    contact_attempts: int
    last_contact_date: datetime | None = None

    application_consent_status: ApplicationConsentStatus | None = None
    application_consent_last_sent_at: datetime | None = None
    application_consent_sent_count: int = 0
    application_consent_last_sent_via: str | None = None
    application_status: ApplicationStatus | None = None
    application_link_last_sent_at: datetime | None = None
    application_link_sent_count: int = 0
    application_link_last_sent_via: str | None = None
    application_progress: int
    application_token: str | None = None
    drug_test_status: DrugTestStatus | None = None
    drug_test_notes: dict | None = None
    orientation_status: OrientationStatus | None = None
    orientation_date: str | None = None
    orientation_notes: dict | None = None
    road_test_status: RoadTestStatus | None = None
    road_test_date: str | None = None
    road_test_notes: dict | None = None
    contract_status: ContractStatus | None = None
    hired_date: datetime | None = None
    source: HiringSource | None = None

    # Checkr screening (background check)
    checkr_candidate_id: str | None = None
    checkr_report_id: str | None = None
    checkr_mvr_status: str | None = None  # legacy field — use mvr_status instead
    checkr_mvr_result: str | None = None  # legacy field — use mvr_result instead
    checkr_background_status: str | None = None
    checkr_background_result: str | None = None
    checkr_ordered_at: datetime | None = None

    # Provider-agnostic MVR screening
    mvr_provider: str | None = None
    mvr_order_id: str | None = None
    mvr_applicant_id: str | None = None
    mvr_status: str | None = None
    mvr_result: str | None = None
    mvr_ordered_at: datetime | None = None
    mvr_completed_at: datetime | None = None
    mvr_report_url: str | None = None

    # FMCSA Clearinghouse
    clearinghouse_status: ClearinghouseStatus | None = None
    clearinghouse_queried_at: datetime | None = None
    clearinghouse_submission_status: ClearinghouseSubmissionStatus | None = None
    clearinghouse_result: ClearinghouseResult | None = None
    clearinghouse_query_type: ClearinghouseQueryType | None = None
    clearinghouse_requested_at: datetime | None = None
    clearinghouse_completed_at: datetime | None = None
    clearinghouse_query_id: str | None = None
    clearinghouse_limited_status: ClearinghouseStatus | None = None
    clearinghouse_limited_result: ClearinghouseResult | None = None
    clearinghouse_limited_submission_status: ClearinghouseSubmissionStatus | None = None
    clearinghouse_limited_completed_at: datetime | None = None
    clearinghouse_limited_query_id: str | None = None
    clearinghouse_screenshot_s3_key: str | None = None
    clearinghouse_limited_screenshot_s3_key: str | None = None

    # CDL review
    cdl_review_status: str | None = None
    cdl_review_notes: str | None = None

    # PSP (Pre-Employment Screening Program)
    psp_provider: str | None = None
    psp_order_id: str | None = None
    psp_status: str | None = None
    psp_result: str | None = None
    psp_ordered_at: datetime | None = None
    psp_completed_at: datetime | None = None
    psp_report_url: str | None = None
    psp_inspection_count: int | None = None
    psp_violation_count: int | None = None
    psp_crash_count: int | None = None
    psp_oos_rate: float | None = None

    # Document references for generated screening PDFs
    psp_report_document_id: int | None = None
    mvr_report_document_id: int | None = None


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
