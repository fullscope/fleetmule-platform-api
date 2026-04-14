from datetime import datetime

from fleetmule_core.models.document import DocumentStatus, EntityType
from pydantic import AnyUrl, ConfigDict
from sqlmodel import SQLModel


class DocumentLabel(SQLModel):
    """A label/tag on a document indicating an issue or notable info."""

    name: str
    severity: str = "info"  # "info" | "warning" | "danger"
    source: str = "manual"  # "ai" | "manual"
    category: str | None = None
    created_at: datetime | None = None


class DocumentLabelAdd(SQLModel):
    """Add a new label to a document."""

    name: str
    severity: str = "info"
    category: str | None = None


class EntityDocumentCreate(SQLModel):
    entity_type: EntityType
    entity_id: int
    requirement_id: int | None = None
    document_type: str
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    notes: str | None = None


class EntityDocumentUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    document_type: str | None = None
    status: DocumentStatus | None = None
    requirement_id: int | None = None
    reviewed_by_id: str | None = None
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    notes: str | None = None
    validation_errors: dict | None = None
    labels: list[dict] | None = None
    summary: str | None = None


class PresignedUrlRequest(SQLModel):
    filename: str
    content_type: str
    entity_type: EntityType
    entity_id: int
    document_type: str


class EntityDocumentFileUpdate(SQLModel):
    filename: str


class EntityDocumentFileCreate(SQLModel):
    s3_key: str
    filename: str
    mime_type: str
    size_bytes: int = 0
    page_count: int | None = None
    is_primary: bool = False


class EntityDocumentFileRead(SQLModel):
    id: int
    document_id: int
    s3_key: str
    filename: str
    mime_type: str
    size_bytes: int
    page_count: int | None = None
    is_primary: bool
    uploaded_at: datetime
    uploaded_by_id: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class PresignedUrlResponse(SQLModel):
    upload_url: AnyUrl
    fields: dict
    key: str


class DocumentLinkRequest(SQLModel):
    entity_type: EntityType
    entity_id: int


class EntityDocumentRead(SQLModel):
    id: int
    client_id: int
    requirement_id: int | None = None
    entity_type: EntityType
    entity_id: int | None = None
    document_type: str
    status: DocumentStatus
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    extracted_data: dict | None = None
    validation_errors: dict | None = None
    labels: list[dict] | None = None
    summary: str | None = None
    reviewed_at: datetime | None = None
    reviewed_by_id: str | None = None
    notes: str | None = None
    created_at: datetime
    updated_at: datetime | None = None

    files: list[EntityDocumentFileRead] = []


class TelegramShareResponse(SQLModel):
    sent_count: int
    failed_count: int
    errors: list[str] = []
