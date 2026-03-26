from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class CredentialStatus(CIEnum):
    missing = "missing"
    submitted = "submitted"
    verified = "verified"
    rejected = "rejected"


class ClientCredential(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "client_credentials"

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )

    portal_name: str = Field(nullable=False, max_length=255)
    portal_url: str | None = Field(default=None, max_length=500)

    # TODO: encrypt with src/db/encryption.py
    username: str = Field(nullable=False, max_length=255)
    # TODO: encrypt with src/db/encryption.py
    password: str = Field(nullable=False, max_length=500)
    # TODO: encrypt with src/db/encryption.py
    mfa_backup_codes: str | None = Field(default=None)

    notes: str | None = Field(default=None)

    status: CredentialStatus = Field(default=CredentialStatus.missing)

    submitted_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    submitted_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    verified_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    verified_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    last_rotated_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
