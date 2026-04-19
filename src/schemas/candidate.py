"""Candidate schemas — domain schemas re-exported from core."""

from fleetmule_core.schemas.candidate import (  # noqa: F401
    CandidateActivityRead,
    CdlReviewUpdate,
    ClearinghouseQueryRequest,
    ClearinghouseTaskStatusResponse,
    DrugTestResultRequest,
    DrugTestScheduleRequest,
    HiringFlagCreate,
    HiringFlagRead,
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
from sqlmodel import SQLModel

from src.schemas.driver import DriverRead


class SendApplicationResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class SendConsentsResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []
