from datetime import UTC, datetime
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, Relationship, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class PevRequestStatus(CIEnum):
    pending = "pending"
    sent = "sent"
    completed = "completed"
    voided = "voided"


class PevAttemptMethod(CIEnum):
    auto = "auto"
    manual = "manual"


class PevRequest(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "pev_requests"

    id: int | None = Field(default=None, primary_key=True)

    employment_history_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("employment_history.id", ondelete="SET NULL"),
            nullable=True,
            unique=True,
            index=True,
        ),
    )
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    esign_agreement_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    status: PevRequestStatus = Field(default=PevRequestStatus.pending)
    employer_email: str | None = Field(default=None, max_length=255)
    employer_name: str | None = Field(default=None, max_length=255)
    auto_attempts_sent: int = Field(default=0)
    max_auto_attempts: int = Field(default=3)
    next_retry_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    attempts: list["PevAttempt"] = Relationship(
        back_populates="pev_request",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "lazy": "selectin"},
    )


class PevAttempt(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "pev_attempts"

    id: int | None = Field(default=None, primary_key=True)

    pev_request_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("pev_requests.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )

    email_sent_to: str = Field(max_length=255)
    method: PevAttemptMethod = Field(default=PevAttemptMethod.auto)

    triggered_by_user_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    sent_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_type=sa.DateTime(timezone=True),
    )
    success: bool = Field(default=True)
    error_message: str | None = Field(default=None)

    pev_request: Optional["PevRequest"] = Relationship(back_populates="attempts")
