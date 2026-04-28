from datetime import datetime

from fleetmule_core.models.document_template import (
    DocumentTemplateCategory,
    DocumentTemplateStatus,
)
from pydantic import ConfigDict
from sqlmodel import SQLModel


class GenerateDocumentRequest(SQLModel):
    """Request body for POST /carriers/{client_id}/documents/generate."""

    template_id: int
    driver_id: int | None = None
    vehicle_id: int | None = None
    financial_fields: dict | None = None
    custom_fields: dict | None = None


class DocumentTemplateCreate(SQLModel):
    name: str
    category: DocumentTemplateCategory
    description: str | None = None
    s3_key: str
    content_html: str | None = None
    placeholders: list | None = None
    is_global: bool = True
    client_id: int | None = None
    status: DocumentTemplateStatus = DocumentTemplateStatus.active
    version: int = 1


class DocumentTemplateUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    category: DocumentTemplateCategory | None = None
    description: str | None = None
    s3_key: str | None = None
    content_html: str | None = None
    placeholders: list | None = None
    is_global: bool | None = None
    client_id: int | None = None
    status: DocumentTemplateStatus | None = None
    version: int | None = None


class DocumentTemplateRead(SQLModel):
    id: int
    name: str
    category: DocumentTemplateCategory
    description: str | None = None
    s3_key: str
    content_html: str | None = None
    placeholders: list | None = None
    is_global: bool
    client_id: int | None = None
    status: DocumentTemplateStatus
    version: int
    created_by: int | None = None
    created_at: datetime
    updated_at: datetime | None = None
