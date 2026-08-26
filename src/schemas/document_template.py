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


class DocumentTemplateSummary(SQLModel):
    """What a carrier-scoped listing returns about a template.

    Deliberately not :class:`DocumentTemplateRead`: that carries ``s3_key``
    and the full ``content_html``, and this listing is on the agent surface,
    where a response is not read once and discarded but appended to a model's
    context for the rest of the conversation. Whole template documents there
    would crowd out the conversation for no gain — the fields below are all
    that is needed to choose a template and fill it.

    ``placeholders`` earns its place for that second reason: it names the
    ``{{custom.*}}`` keys the template expects, which is otherwise
    unobtainable and leaves the caller guessing at the generate call.
    """

    id: int
    name: str
    category: DocumentTemplateCategory
    description: str | None = None
    placeholders: list | None = None
    is_global: bool
    status: DocumentTemplateStatus
    version: int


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
