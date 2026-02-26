from datetime import datetime
from uuid import UUID

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.esign import (
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignCategory,
    EsignSignerRole,
    EsignSignerStatus,
    EsignStatus,
)


class EsignTemplateCreate(SQLModel):
    name: str
    description: str | None = None
    category: EsignCategory = EsignCategory.onboarding
    s3_key: str
    fields_definition: dict | None = {}


class EsignTemplateUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    category: EsignCategory | None = None
    status: EsignStatus | None = None
    fields_definition: dict | None = None


class EsignTemplateRead(SQLModel):
    id: int
    client_id: int
    name: str
    description: str | None = None
    category: EsignCategory
    s3_key: str
    status: EsignStatus
    fields_definition: dict | None = None
    created_at: datetime
    updated_at: datetime | None = None


class EsignAgreementCreate(SQLModel):
    template_id: int
    entity_type: EsignAgreementEntityType
    entity_id: int = 0
    signers: list[dict]  # List of {name, email, role, order}


class EsignSignerRead(SQLModel):
    id: int
    agreement_id: int
    name: str
    email: str
    role: EsignSignerRole
    order: int
    status: EsignSignerStatus
    signed_at: datetime | None = None
    created_at: datetime


class EsignAgreementRead(SQLModel):
    id: int
    uuid: UUID
    client_id: int
    template_id: int
    entity_type: EsignAgreementEntityType
    entity_id: int
    status: EsignAgreementStatus
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    signers: list[EsignSignerRead] = []
    template_name: str | None = None


class EsignSignatureCreate(SQLModel):
    signer_name: str
    signature_data: str
    user_agent: str
