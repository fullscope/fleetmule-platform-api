from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel, UniqueConstraint

from .base import CRUDMixin, TimestampMixin


class ApplicationSectionStatus(str, Enum):
    incomplete = "incomplete"
    complete = "complete"


class ApplicationSectionId(str, Enum):
    personal_info = "personal_info"
    employment_history = "employment_history"
    driving_history = "driving_history"
    violations = "violations"
    education = "education"
    disclosures = "disclosures"


class ApplicationSectionBase(SQLModel):
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    section_id: ApplicationSectionId = Field(nullable=False)
    data: dict = Field(default={}, sa_column=Column(sa.JSON))
    status: ApplicationSectionStatus = Field(
        default=ApplicationSectionStatus.incomplete
    )
    is_locked: bool = Field(default=False)
    locked_at: Optional[datetime] = Field(default=None)
    locked_by_id: Optional[str] = Field(default=None, max_length=255)


class ApplicationSection(
    ApplicationSectionBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "application_sections"
    __table_args__ = (
        UniqueConstraint("driver_id", "section_id", name="uq_app_section"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)


class ApplicationSignatureBase(SQLModel):
    driver_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    signer_name: str = Field(nullable=False, max_length=255)
    signature_data: str = Field(nullable=False)  # base64 image or similar
    ip_address: Optional[str] = Field(default=None, max_length=50)
    user_agent: Optional[str] = Field(default=None, max_length=500)
    signed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ApplicationSignature(
    ApplicationSignatureBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "application_signatures"

    id: Optional[int] = Field(default=None, primary_key=True)
