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
from sqlmodel import Field, SQLModel

from src.utils.filenames import sanitize_filename

_ALLOWED_CONTENT_TYPES = frozenset(
    {
        "application/pdf",
        # Images
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/gif",
        "image/heic",
        "image/heif",
        "image/webp",
        "image/tiff",
        "image/bmp",
        # Office documents
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        # Text
        "text/plain",
        "text/csv",
        # Generic binary
        "application/octet-stream",
    }
)


class PresignedUrlRequest(SQLModel):
    filename: str
    content_type: str
    entity_type: EntityType
    entity_id: int
    document_type: str = Field(max_length=50)

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        """Restrict to a safe MIME type allowlist to prevent stored XSS."""
        if v not in _ALLOWED_CONTENT_TYPES:
            raise ValueError("Unsupported content type")
        return v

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
