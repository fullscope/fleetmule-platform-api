from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.driver import LifecycleStage
from src.schemas.driver import DriverRead


class StageUpdate(SQLModel):
    stage: LifecycleStage
    notes: Optional[str] = None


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
