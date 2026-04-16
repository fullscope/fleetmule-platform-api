from datetime import datetime
from typing import Any, Literal

from fleetmule_core.models.candidate import FlagStatus, FlagType
from fleetmule_core.models.driver import ClearinghouseQueryType, LifecycleStage
from sqlmodel import SQLModel

from src.schemas.driver import DriverRead


class StageUpdate(SQLModel):
    stage: LifecycleStage
    notes: str | None = None


class HiringFlagCreate(SQLModel):
    type: FlagType
    severity: str = "warning"
    message: str


class HiringFlagRead(SQLModel):
    id: int
    driver_id: int
    type: FlagType
    severity: str
    message: str
    status: FlagStatus
    resolved_at: datetime | None = None
    resolved_by_id: str | None = None
    created_at: datetime


class CdlReviewUpdate(SQLModel):
    status: Literal["verified", "failed"]
    notes: str | None = None


class DrugTestScheduleRequest(SQLModel):
    scheduling_url: str
    clinic_name: str | None = None
    scheduled_date: str | None = None


class DrugTestResultRequest(SQLModel):
    result: Literal["passed", "failed", "cancelled"]
    notes: str | None = None


class MarkStepCompleteRequest(SQLModel):
    step: Literal[
        "cdl_review",
        "clearinghouse",
        "psp",
        "mvr",
        "background",
        "drug_test",
        "contracts",
        "orientation",
        "road_test",
    ]
    notes: str | None = None


class OrientationScheduleRequest(SQLModel):
    scheduled_date: str
    notes: str | None = None


class OrientationResultRequest(SQLModel):
    result: Literal["completed", "no_show"]
    notes: str | None = None


class RoadTestScheduleRequest(SQLModel):
    scheduled_date: str
    notes: str | None = None


class RoadTestResultRequest(SQLModel):
    result: Literal["passed", "failed"]
    notes: str | None = None


class SendApplicationRequest(SQLModel):
    """Optional body for send-application endpoint to control delivery channels."""

    send_email: bool = True
    send_sms: bool = False


class SendConsentsRequest(SQLModel):
    """Optional body for send-consents endpoint to control delivery channels."""

    send_email: bool = True
    send_sms: bool = False


class SendSmsRequest(SQLModel):
    sms_type: str
    custom_message: str | None = None


class CandidateActivityRead(SQLModel):
    id: int
    type: str
    description: str
    metadata_: dict[str, Any] | None = None
    actor_id: str | None = None
    created_at: datetime


class VerificationResult(SQLModel):
    """Unified response schema for MVR, Background Check, Clearinghouse, and PSP status."""

    verification_type: str
    status: str | None = None
    result: str | None = None
    requested_at: datetime | None = None
    completed_at: datetime | None = None
    report_url: str | None = None
    # PSP aggregate stats (populated for PSP checks only)
    inspection_count: int | None = None
    violation_count: int | None = None
    crash_count: int | None = None
    oos_rate: float | None = None


class ClearinghouseQueryRequest(SQLModel):
    """Request payload for clearinghouse query with query type."""

    query_type: ClearinghouseQueryType = ClearinghouseQueryType.limited


class SendApplicationResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class SendConsentsResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class ClearinghouseTaskStatusResponse(SQLModel):
    """Response for polling clearinghouse browser task status."""

    task_id: str
    status: str
    error: str | None = None


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []
