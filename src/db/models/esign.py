from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class EsignCategory(str, Enum):
    onboarding = "onboarding"
    safety = "safety"
    contract = "contract"


class EsignStatus(str, Enum):
    active = "active"
    archived = "archived"


class EsignAgreementEntityType(str, Enum):
    driver = "driver"


class EsignAgreementStatus(str, Enum):
    pending = "pending"
    partially_signed = "partially_signed"
    completed = "completed"
    voided = "voided"


class EsignSignerRole(str, Enum):
    signer = "signer"
    viewer = "viewer"


class EsignSignerStatus(str, Enum):
    pending = "pending"
    sent = "sent"
    viewed = "viewed"
    signed = "signed"
    declined = "declined"


class EsignEventType(str, Enum):
    viewed = "viewed"
    signed = "signed"
    email_sent = "email_sent"


class EsignArtifactType(str, Enum):
    final_pdf = "final_pdf"
    audit_log = "audit_log"


class EsignTemplateBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=255)
    description: Optional[str] = Field(default=None)
    category: EsignCategory = Field(default=EsignCategory.onboarding)
    s3_key: str = Field(nullable=False, max_length=1024)
    status: EsignStatus = Field(default=EsignStatus.active)

    # JSON definition of placeholders: { id, type, x, y, page, required }
    fields_definition: Optional[dict] = Field(
        default={},
        sa_column=Column("fields", sa.JSON, nullable=True),
    )


class EsignTemplate(EsignTemplateBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_templates"

    id: Optional[int] = Field(default=None, primary_key=True)


class EsignAgreementBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    template_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_templates.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        ),
    )
    entity_type: EsignAgreementEntityType = Field(nullable=False)
    entity_id: int = Field(nullable=False, index=True)
    status: EsignAgreementStatus = Field(default=EsignAgreementStatus.pending)

    completed_at: Optional[datetime] = Field(default=None)


class EsignAgreement(
    EsignAgreementBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "esign_agreements"

    id: Optional[int] = Field(default=None, primary_key=True)
    uuid: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )


class EsignSignerBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    name: str = Field(nullable=False, max_length=100)
    email: str = Field(nullable=False, max_length=255)
    role: EsignSignerRole = Field(default=EsignSignerRole.signer)
    order: int = Field(default=1)  # signing order
    status: EsignSignerStatus = Field(default=EsignSignerStatus.pending)

    signed_at: Optional[datetime] = Field(default=None)
    ip_address: Optional[str] = Field(default=None, max_length=50)


class EsignSigner(EsignSignerBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_signers"

    id: Optional[int] = Field(default=None, primary_key=True)
    token: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )


class EsignEventBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: EsignEventType = Field(nullable=False)
    description: str = Field(nullable=False)
    ip_address: Optional[str] = Field(default=None, max_length=50)
    user_agent: Optional[str] = Field(default=None, max_length=500)


class EsignEvent(EsignEventBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_events"

    id: Optional[int] = Field(default=None, primary_key=True)


class EsignArtifactBase(SQLModel):
    agreement_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("esign_agreements.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    type: EsignArtifactType = Field(nullable=False)
    s3_key: str = Field(nullable=False, max_length=1024)
    filename: str = Field(nullable=False, max_length=255)
    size_bytes: int = Field(default=0)


class EsignArtifact(EsignArtifactBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "esign_artifacts"

    id: Optional[int] = Field(default=None, primary_key=True)
