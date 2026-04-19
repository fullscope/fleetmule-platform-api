"""Document schemas — domain schemas re-exported from core."""

from fleetmule_core.models.document import EntityType
from fleetmule_core.schemas.document import (  # noqa: F401
    DocumentLabel,
    DocumentLabelAdd,
    DocumentLinkRequest,
    EntityDocumentCreate,
    EntityDocumentFileCreate,
    EntityDocumentFileRead,
    EntityDocumentFileUpdate,
    EntityDocumentRead,
    EntityDocumentUpdate,
    TelegramShareResponse,
)
from pydantic import AnyUrl
from sqlmodel import SQLModel


class PresignedUrlRequest(SQLModel):
    filename: str
    content_type: str
    entity_type: EntityType
    entity_id: int
    document_type: str


class PresignedUrlResponse(SQLModel):
    upload_url: AnyUrl
    fields: dict
    key: str
