from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class CandidateChecklistStatus(CIEnum):
    pending = "pending"
    completed = "completed"
    failed = "failed"


class FlagType(CIEnum):
    safety = "safety"
    compliance = "compliance"
    manual_review = "manual_review"


class FlagStatus(CIEnum):
    open = "open"
    resolved = "resolved"


class CandidateChecklistBase(SQLModel):
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    stage: str = Field(nullable=False, max_length=50)
    item_key: str = Field(nullable=False, max_length=100)
    status: CandidateChecklistStatus = Field(default=CandidateChecklistStatus.pending)
    completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    completed_by_id: str | None = Field(default=None, max_length=255)


class CandidateChecklist(
    CandidateChecklistBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "candidate_checklists"

    id: int | None = Field(default=None, primary_key=True)


class CandidateActivityBase(SQLModel):
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: str = Field(nullable=False, max_length=50)  # stage_change, note, email, etc.
    description: str = Field(nullable=False)
    metadata_: dict | None = Field(
        default=None,
        sa_column=Column("metadata", sa.JSON, nullable=True),
    )
    actor_id: str | None = Field(default=None, max_length=255)


class CandidateActivity(
    CandidateActivityBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "candidate_activities"

    id: int | None = Field(default=None, primary_key=True)


class HiringFlagBase(SQLModel):
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: FlagType = Field(nullable=False)
    severity: str = Field(default="warning", max_length=20)
    message: str = Field(nullable=False)
    status: FlagStatus = Field(default=FlagStatus.open)
    resolved_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    resolved_by_id: str | None = Field(default=None, max_length=255)


class HiringFlag(HiringFlagBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "hiring_flags"

    id: int | None = Field(default=None, primary_key=True)
