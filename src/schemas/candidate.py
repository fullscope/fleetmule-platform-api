from datetime import datetime
from typing import Any, Literal, Optional

from sqlmodel import SQLModel

from src.db.models.candidate import FlagStatus, FlagType
from src.db.models.driver import LifecycleStage
from src.schemas.driver import DriverRead


class StageUpdate(SQLModel):
    stage: LifecycleStage
    notes: Optional[str] = None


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
    resolved_at: Optional[datetime] = None
    resolved_by_id: Optional[str] = None
    created_at: datetime


class CdlReviewUpdate(SQLModel):
    status: Literal["verified", "failed"]
    notes: Optional[str] = None


class DrugTestScheduleRequest(SQLModel):
    scheduling_url: str
    clinic_name: Optional[str] = None
    scheduled_date: Optional[str] = None


class DrugTestResultRequest(SQLModel):
    result: Literal["passed", "failed", "cancelled"]
    notes: Optional[str] = None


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
    notes: Optional[str] = None


class OrientationScheduleRequest(SQLModel):
    scheduled_date: str
    notes: Optional[str] = None


class OrientationResultRequest(SQLModel):
    result: Literal["completed", "no_show"]
    notes: Optional[str] = None


class RoadTestScheduleRequest(SQLModel):
    scheduled_date: str
    notes: Optional[str] = None


class RoadTestResultRequest(SQLModel):
    result: Literal["passed", "failed"]
    notes: Optional[str] = None


class SendApplicationRequest(SQLModel):
    """Optional body for send-application endpoint to control delivery channels."""

    send_email: bool = True
    send_sms: bool = False


class SendSmsRequest(SQLModel):
    sms_type: str
    custom_message: Optional[str] = None


class CandidateActivityRead(SQLModel):
    id: int
    type: str
    description: str
    metadata_: Optional[dict[str, Any]] = None
    actor_id: Optional[str] = None
    created_at: datetime


class VerificationResult(SQLModel):
    """Unified response schema for MVR, Background Check, Clearinghouse, and PSP status."""

    verification_type: str
    status: Optional[str] = None
    result: Optional[str] = None
    requested_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    report_url: Optional[str] = None
    # PSP aggregate stats (populated for PSP checks only)
    inspection_count: Optional[int] = None
    violation_count: Optional[int] = None
    crash_count: Optional[int] = None
    oos_rate: Optional[float] = None


class ClearinghouseQueryRequest(SQLModel):
    """Request payload for clearinghouse query with query type."""

    query_type: Literal["full", "limited"] = "limited"


class SendApplicationResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class SendConsentsResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []
