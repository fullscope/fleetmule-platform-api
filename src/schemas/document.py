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
from pydantic import AnyUrl, ConfigDict, field_validator
from sqlmodel import Field, SQLModel

from src.utils.filenames import HTML_CONTENT_TYPE, sanitize_filename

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

# Entity documents additionally accept HTML — compliance paperwork frequently
# arrives as a portal print-out saved as ``.html`` (MVR results, Clearinghouse
# queries).  It stays out of ``_ALLOWED_CONTENT_TYPES`` so task and dispute
# attachments are unaffected, and it is only safe here because
# ``download_document_file`` refuses to hand HTML out with an inline
# disposition (see ``is_inline_unsafe``).
_ALLOWED_DOCUMENT_CONTENT_TYPES = _ALLOWED_CONTENT_TYPES | {HTML_CONTENT_TYPE}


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
        if v not in _ALLOWED_DOCUMENT_CONTENT_TYPES:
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


class EntityDocumentCountRead(SQLModel):
    """One entity's document tally, for the counts rollup.

    Deliberately four small fields. This exists to answer "which drivers have
    documents" — a question that otherwise costs one ``list_documents`` call
    per driver, each returning whole document rows — so anything that made a
    row expensive would give the calling agent a reason to go back to the
    per-record sweep. The name is included for the same reason: without it
    the answer is a page of ids, and resolving those means paging the drivers
    list as well.
    """

    entity_id: int
    entity_name: str | None = None
    document_count: int
    file_count: int


class CdlLicenseNumberUpdate(SQLModel):
    """A person's correction of the licence number read off a CDL.

    The cap matches ``drivers.license_number`` (``max_length=50``): the
    corrected number is what an MVR/PSP order is checked against, and one
    longer than the driver record can hold could never match it. Surrounding
    whitespace is stripped before the length check, so a blank or
    space-only value is a 422 here rather than a "correction" to nothing;
    normalising the number itself (case, separators) is core's job, done the
    same way for the stored CDL reading and the driver record.
    """

    model_config = ConfigDict(extra="ignore")

    license_number: str = Field(min_length=1, max_length=50)

    @field_validator("license_number", mode="before")
    @classmethod
    def strip_license_number(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v
