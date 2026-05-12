"""Candidate schemas — domain schemas re-exported from core."""

from typing import Literal

from fleetmule_core.schemas.candidate import (  # noqa: F401
    CandidateActivityRead,
    CdlReviewUpdate,
    ClearinghouseQueryRequest,
    ClearinghouseTaskStatusResponse,
    DrugTestResultRequest,
    DrugTestScheduleRequest,
    HiringFlagCreate,
    HiringFlagRead,
    InsuranceNotificationResponseRequest,
    MarkStepCompleteRequest,
    OrientationResultRequest,
    OrientationScheduleRequest,
    RoadTestResultRequest,
    RoadTestScheduleRequest,
    SendApplicationRequest,
    SendConsentsRequest,
    SendSmsRequest,
    StageUpdate,
    VerificationResult,
)
from sqlmodel import Field, SQLModel

from src.schemas.driver import DriverRead


class WithdrawRequest(SQLModel):
    """Request body for withdraw-application and withdraw-consents endpoints."""

    reason: str | None = Field(default=None, max_length=500)


class RejectApplicationRequest(SQLModel):
    """Request body for reject-application endpoint."""

    reason: str | None = Field(default=None, max_length=500)


class SendApplicationResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class SendConsentsResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []


class CdlDocumentItem(SQLModel):
    """Single CDL document file with presigned URL."""

    document_type: str
    file_id: int
    url: str
    filename: str
    mime_type: str


class ScreeningReviewResponse(SQLModel):
    """AI screening review result."""

    summary: str
    decision: Literal["pass", "flag_for_review"]
    key_findings: list[str]
    risk_factors: list[str]


class AiReviewAcceptedResponse(SQLModel):
    """Response when an async AI review is queued."""

    status: str
    message: str
