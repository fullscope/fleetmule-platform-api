from datetime import UTC, datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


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
    signature_data: str | None = Field(default=None)  # drawn signature as base64 PNG
    ip_address: str | None = Field(default=None, max_length=50)
    user_agent: str | None = Field(default=None, max_length=500)
    signed_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )


class ApplicationSignature(
    ApplicationSignatureBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "application_signatures"

    id: int | None = Field(default=None, primary_key=True)
