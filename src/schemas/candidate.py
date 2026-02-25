from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import ConfigDict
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


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []
