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
from pydantic import AnyUrl, field_validator
from sqlmodel import SQLModel

from src.utils.filenames import sanitize_filename


class PresignedUrlRequest(SQLModel):
    filename: str
    content_type: str
    entity_type: EntityType
    entity_id: int
    document_type: str

    @field_validator("filename")
    @classmethod
    def clean_filename(cls, v: str) -> str:
        return sanitize_filename(v)

    @field_validator("document_type")
    @classmethod
    def clean_document_type(cls, v: str) -> str:
        """Strip whitespace; S3 key sanitization happens at key-build time."""
        v = v.strip()
        if not v:
            return "general"
        return v


class PresignedUrlResponse(SQLModel):
    upload_url: AnyUrl
    fields: dict
    key: str
