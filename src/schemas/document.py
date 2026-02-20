from datetime import datetime
from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.document import DocumentStatus, EntityType


class EntityDocumentCreate(SQLModel):
    entity_type: EntityType
    entity_id: int
    document_type: str
    issue_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    notes: Optional[str] = None


class EntityDocumentUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: Optional[DocumentStatus] = None
    issue_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    notes: Optional[str] = None
    validation_errors: Optional[dict] = None


class EntityDocumentRead(SQLModel):
    id: int
    client_id: int
    entity_type: EntityType
    entity_id: int
    document_type: str
    status: DocumentStatus
    issue_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    extracted_data: Optional[dict] = None
    validation_errors: Optional[dict] = None
    reviewed_at: Optional[datetime] = None
    notes: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class PresignedUrlRequest(SQLModel):
    filename: str
    content_type: str
    entity_type: EntityType
    entity_id: int
    document_type: str
