from datetime import datetime
from typing import Optional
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
    description: Optional[str] = None
    category: EsignCategory = EsignCategory.onboarding
    s3_key: str
    fields_definition: Optional[dict] = {}


class EsignTemplateUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = None
    description: Optional[str] = None
    category: Optional[EsignCategory] = None
    status: Optional[EsignStatus] = None
    fields_definition: Optional[dict] = None


class EsignTemplateRead(SQLModel):
    id: int
    client_id: int
    name: str
    description: Optional[str] = None
    category: EsignCategory
    s3_key: str
    status: EsignStatus
    fields_definition: Optional[dict] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class EsignAgreementCreate(SQLModel):
    template_id: int
    entity_type: EsignAgreementEntityType
    entity_id: int
    signers: list[dict]  # List of {name, email, role, order}


class EsignAgreementRead(SQLModel):
    id: int
    uuid: UUID
    client_id: int
    template_id: int
    entity_type: EsignAgreementEntityType
    entity_id: int
    status: EsignAgreementStatus
    completed_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class EsignSignerRead(SQLModel):
    id: int
    agreement_id: int
    name: str
    email: str
    role: EsignSignerRole
    order: int
    status: EsignSignerStatus
    signed_at: Optional[datetime] = None
    created_at: datetime
