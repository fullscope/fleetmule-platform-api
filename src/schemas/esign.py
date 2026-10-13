from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from fleetmule_core.models.document import EntityType
from fleetmule_core.models.esign import (
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignCategory,
    EsignPackageStatus,
    EsignSignerOrderMode,
    EsignSignerRole,
    EsignSignerStatus,
    EsignSigningMode,
    EsignStatus,
    RendererType,
)
from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel

# ---------------------------------------------------------------------------
# Cross-carrier "my agreements" schemas
# ---------------------------------------------------------------------------


class MyPackageAgreementRead(SQLModel):
    """Per-agreement row nested inside MyPackageRead.

    Carries enough information for MuleSign's package table to show each
    document's signing status without a separate detail fetch.
    """

    id: int
    uuid: UUID
    template_id: int
    template_name: str | None = None
    name: str | None = None
    status: EsignAgreementStatus
    package_order: int
    completed_at: datetime | None = None


class MyPackageRead(SQLModel):
    """Cross-carrier package read schema enriched with carrier context.

    Returned by GET /esign/my-packages.  Mirrors EsignPackageListRead but adds
    carrier_id + carrier_name and replaces agreements with MyPackageAgreementRead
    so per-agreement status is always present.
    """

    id: int
    uuid: UUID
    carrier_id: int
    carrier_name: str | None = None
    name: str
    entity_type: EsignAgreementEntityType
    entity_id: int
    signer_name: str
    signer_email: str
    status: EsignPackageStatus
    completed_at: datetime | None = None
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    agreements: list[MyPackageAgreementRead] = []


class MyAgreementRead(SQLModel):
    """Lightweight agreement read schema enriched with carrier context.

    Table columns (Pencil frame 11.1):
      - Document  → ``name``
      - Agreement → ``template_name`` (agreement/document type)
      - Status    → ``status``
      - Updated   → ``updated_at``
      - Signer    → ``signer_name`` / ``signer_email`` (primary signer, lowest order)
    """

    id: int
    carrier_id: int
    carrier_name: str | None = None
    name: str | None = None
    template_name: str | None = None
    status: EsignAgreementStatus
    entity_type: EsignAgreementEntityType
    entity_id: int
    package_id: int | None = None
    archived_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    signer_name: str | None = None
    signer_email: str | None = None


class MyAgreementStatsRead(SQLModel):
    """Aggregate agreement counts across all of the user's carriers.

    KPI card mapping (Pencil frame 11.1):
      - "Out for signature" → ``out_for_signature``  (pending + partially_signed)
      - "Completed"        → ``completed``
      - "Drafts"           → ``drafts``              (always 0 — no draft state exists)
      - "Dismissed"        → ``dismissed``           (voided)

    Legacy fields (``pending``, ``partially_signed``, ``voided``) are kept for
    backward compatibility with any existing consumers.
    """

    # Design KPI card fields
    out_for_signature: int = 0
    completed: int = 0
    drafts: int = 0
    dismissed: int = 0
    total: int = 0

    # Legacy / backward-compat fields
    pending: int = 0
    partially_signed: int = 0
    voided: int = 0

    @field_validator(
        "out_for_signature",
        "completed",
        "drafts",
        "dismissed",
        "total",
        "pending",
        "partially_signed",
        "voided",
        mode="before",
    )
    @classmethod
    def _coerce_counts(cls, v: int | None) -> int:
        # All count fields default to 0; coerce NULL to 0 so aggregate queries
        # that return NULL (e.g. COUNT over empty sets) don't crash serialisation.
        return 0 if v is None else v


# ---------------------------------------------------------------------------
# Attachment schemas
# ---------------------------------------------------------------------------


class EsignAttachmentItem(SQLModel):
    """Typed schema for esign attachment metadata."""

    s3_key: str
    filename: str
    content_type: str
    size_bytes: int | None = None


class EsignAttachmentUploadResponse(SQLModel):
    """Response schema for the esign attachment upload endpoint."""

    s3_key: str
    filename: str
    content_type: str
    size_bytes: int


# ---------------------------------------------------------------------------
# Template Package schemas
# ---------------------------------------------------------------------------


class EsignTemplatePackageTemplateRead(SQLModel):
    """Lightweight template info nested inside a template package response."""

    id: int
    name: str
    category: EsignCategory
    order: int = 1


class EsignTemplatePackageCreate(SQLModel):
    name: str
    description: str | None = None
    template_ids: list[int]


class EsignTemplatePackageUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    template_ids: list[int] | None = None


class EsignTemplatePackageRead(SQLModel):
    id: int
    client_id: int
    name: str
    description: str | None = None
    status: EsignStatus
    templates: list[EsignTemplatePackageTemplateRead] = []
    created_at: datetime
    updated_at: datetime | None = None


class EsignTemplatePackageListRead(SQLModel):
    id: int
    client_id: int
    name: str
    description: str | None = None
    status: EsignStatus
    template_count: int = 0
    created_at: datetime
    updated_at: datetime | None = None


# ---------------------------------------------------------------------------
# Structured field-definition models (for the enriched fields_definition JSON)
# ---------------------------------------------------------------------------


class EsignFieldDef(SQLModel):
    """Definition of a single form field within a template section."""

    id: str
    label: str
    type: str = "text"  # text, date, select, radio, checkbox, textarea, signature
    required: bool = False
    placeholder: str | None = None
    signer_role: str | None = None  # which signer role fills this field
    order: int = 0
    options: list[str] | None = None  # for select fields
    default_value: str | None = None
    auto_fill: str | None = None  # e.g. "driver.fullName", "company.name", "date.today"
    sample_value: str | None = None  # example value shown in overlay PDF preview
    filled_by: str | None = (
        None  # "sender" | "signer" | None (None = legacy, treated as "signer")
    )
    description: str | None = None  # per-field helper/description text


class EsignRepeatableSubFieldDef(SQLModel):
    """A single sub-field within a repeatable group."""

    id: str
    label: str
    type: str = "text"
    required: bool = False
    placeholder: str | None = None
    options: list[str] | None = None
    default_value: str | None = None


class EsignRepeatableGroupDef(SQLModel):
    """Definition of a repeatable field group (e.g., accident records).

    Lives inside a section's fields array with type='repeatable_group'.
    Values are stored flat in field_values using double-underscore indexing:
    {group_id}__{index}__{sub_field_id} (e.g., accidents__0__date).
    """

    id: str
    type: str = "repeatable_group"
    label: str
    signer_role: str | None = None
    filled_by: str | None = None
    required: bool = False
    min_rows: int = 0
    max_rows: int = 10
    default_rows: int = 0
    fields: list[EsignRepeatableSubFieldDef] = []


class EsignSectionDef(SQLModel):
    """Definition of a form section within a template."""

    id: str
    title: str
    order: int = 0
    description: str | None = None
    fields: list[EsignFieldDef] = []


class EsignSignerRoleDef(SQLModel):
    """Definition of a signer role for a template."""

    role: str
    label: str
    order: int = 1


class EsignFieldsDefinition(SQLModel):
    """Full fields definition structure for an eSign template."""

    sections: list[EsignSectionDef] = []
    signer_roles: list[EsignSignerRoleDef] = []
    # Keep backward compatibility
    signers: list[dict] | None = None
    fields: list[dict] | None = None


# ---------------------------------------------------------------------------
# Template schemas
# ---------------------------------------------------------------------------


class EsignTemplateCreate(SQLModel):
    name: str
    description: str | None = None
    category: EsignCategory = EsignCategory.onboarding
    s3_key: str | None = None
    content_html: str | None = None
    fields_definition: dict | None = {}
    is_global: bool = False
    is_importable: bool = True
    renderer_type: RendererType = RendererType.html
    overlay_config: dict | None = None
    attachments: list[EsignAttachmentItem] | None = None
    signing_mode: EsignSigningMode = EsignSigningMode.guided
    default_signer_order_mode: EsignSignerOrderMode = EsignSignerOrderMode.sequential


class EsignTemplateUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    description: str | None = None
    category: EsignCategory | None = None
    status: EsignStatus | None = None
    s3_key: str | None = None
    content_html: str | None = None
    fields_definition: dict | None = None
    is_importable: bool | None = None
    renderer_type: RendererType | None = None
    overlay_config: dict | None = None
    attachments: list[EsignAttachmentItem] | None = None
    signing_mode: EsignSigningMode | None = None
    default_signer_order_mode: EsignSignerOrderMode | None = None


class EsignTemplateListRead(SQLModel):
    """Lightweight schema for template list endpoints.

    Excludes content_html, attachments, fields_definition, and renderer_type.
    Frontend uses signer_count (computed) instead of fields_definition.
    signer_roles is extracted from fields_definition for the send-document dialog.
    description is kept because the library panel displays it.
    """

    id: int
    client_id: int | None = None
    is_global: bool = False
    is_importable: bool
    name: str
    description: str | None = None
    category: EsignCategory
    s3_key: str | None = None
    is_form_based: bool = False
    status: EsignStatus
    signer_count: int = 0
    signer_roles: list[dict[str, Any]] | None = None
    locked_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    default_signer_order_mode: str = "sequential"


class EsignTemplateRead(SQLModel):
    id: int
    client_id: int | None = None
    is_global: bool = False
    is_importable: bool
    name: str
    description: str | None = None
    category: EsignCategory
    s3_key: str | None = None
    content_html: str | None = None
    status: EsignStatus
    fields_definition: dict | None = None
    renderer_type: RendererType = RendererType.html
    overlay_config: dict | None = None
    signing_mode: EsignSigningMode = EsignSigningMode.guided
    default_signer_order_mode: str = "sequential"
    locked_at: datetime | None = None
    locked_by_id: int | None = None
    created_at: datetime
    updated_at: datetime | None = None
    attachments: list[EsignAttachmentItem] | None = None


# ---------------------------------------------------------------------------
# Agreement schemas
# ---------------------------------------------------------------------------


class EsignAgreementCreate(SQLModel):
    template_id: int
    name: str | None = None
    entity_type: EsignAgreementEntityType
    entity_id: int = 0
    signers: list[dict]  # List of {name, email, role, order}
    field_values: dict[str, str] | None = None  # Sender-provided field values
    attachments: list[EsignAttachmentItem] | None = (
        None  # Additional attachments shown to signer
    )
    # None = inherit from template's default_signer_order_mode; explicit value overrides.
    signer_order_mode: EsignSignerOrderMode | None = None


class EsignAgreementUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None


class EsignSignerRead(SQLModel):
    id: int
    agreement_id: int
    name: str
    email: str
    role: EsignSignerRole
    order: int
    status: EsignSignerStatus
    token: UUID
    signed_at: datetime | None = None
    created_at: datetime


class EsignSignerSummaryRead(SQLModel):
    """Signer read schema without the secret signing token.

    Used in list-level responses to avoid leaking tokens.
    """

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
    name: str | None = None
    entity_type: EsignAgreementEntityType
    entity_id: int
    status: EsignAgreementStatus
    completed_at: datetime | None = None
    archived_at: datetime | None = None
    field_values: dict | None = None
    attachments: list[EsignAttachmentItem] | None = None
    created_at: datetime
    updated_at: datetime | None = None
    signers: list[EsignSignerRead] = []
    template_name: str | None = None
    package_id: int | None = None
    signer_order_mode: str = "sequential"


class EsignSignerBrief(SQLModel):
    """Minimal signer info for agreement list views."""

    name: str
    email: str
    status: EsignSignerStatus


class EsignAgreementListRead(SQLModel):
    """Agreement list schema — excludes field_values/attachments, slim signers."""

    id: int
    uuid: UUID
    client_id: int
    template_id: int
    name: str | None = None
    entity_type: EsignAgreementEntityType
    entity_id: int
    status: EsignAgreementStatus
    completed_at: datetime | None = None
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    signers: list[EsignSignerBrief] = []
    template_name: str | None = None
    package_id: int | None = None
    signer_order_mode: str = "sequential"


# ---------------------------------------------------------------------------
# Signature / signing schemas
# ---------------------------------------------------------------------------


_SIGNATURE_DATA_MAX_LENGTH = 500_000
_SIGNATURE_DATA_PREFIX = "data:image/"


class EsignSignatureCreate(SQLModel):
    signer_name: str
    signature_data: str
    # Image of the signer's adopted initials. Stamped into their ``initials``
    # fields; when omitted those fields fall back to ``signature_data``.
    initials_data: str | None = None
    user_agent: str
    field_values: dict | None = None
    send_copy_email: str | None = None

    @field_validator("send_copy_email", mode="before")
    @classmethod
    def validate_send_copy_email(cls, v: str | None) -> str | None:
        if not v or not v.strip():
            return None
        v = v.strip()
        # Basic format check — @ present and domain part contains a dot
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Invalid email format")
        return v

    @field_validator("signature_data")
    @classmethod
    def validate_signature_data(cls, v: str) -> str:
        if len(v) > _SIGNATURE_DATA_MAX_LENGTH:
            raise ValueError(
                f"signature_data exceeds maximum allowed size of {_SIGNATURE_DATA_MAX_LENGTH} characters"
            )
        if not v.startswith(_SIGNATURE_DATA_PREFIX):
            raise ValueError(
                "signature_data must be a valid image data URI starting with 'data:image/'"
            )
        return v

    @field_validator("initials_data")
    @classmethod
    def validate_initials_data(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if len(v) > _SIGNATURE_DATA_MAX_LENGTH:
            raise ValueError(
                f"initials_data exceeds maximum allowed size of {_SIGNATURE_DATA_MAX_LENGTH} characters"
            )
        if not v.startswith(_SIGNATURE_DATA_PREFIX):
            raise ValueError(
                "initials_data must be a valid image data URI starting with 'data:image/'"
            )
        return v


# ---------------------------------------------------------------------------
# PDF preview schemas
# ---------------------------------------------------------------------------


class EsignPreviewPdfRequest(SQLModel):
    """Request body for the authenticated template editor preview-PDF endpoint."""

    content_html: str = ""
    template_name: str = "Preview"
    fields_definition: dict | None = None
    renderer_type: RendererType = RendererType.html
    overlay_config: dict | None = None
    s3_key: str | None = None


class PublicPreviewPdfRequest(SQLModel):
    """Request body for the public signer preview-PDF endpoint."""

    field_values: dict[str, str] | None = None


# ---------------------------------------------------------------------------
# Send-preview schemas
# ---------------------------------------------------------------------------


class EsignSendPreviewField(SQLModel):
    """A field in the send preview, enriched with auto-fill values."""

    id: str
    label: str
    type: str = "text"
    required: bool = False
    filled_by: str = "signer"
    sender_required: bool = False  # True when filled_by=="sender" AND required==True
    placeholder: str | None = None
    options: list[str] | None = None
    default_value: str | None = None
    auto_fill_value: str | None = None
    auto_fill_source: str | None = None
    signer_role: str | None = None
    description: str | None = None  # per-field helper/description text


class EsignSendPreviewSection(SQLModel):
    id: str
    title: str
    description: str | None = None
    fields: list[EsignSendPreviewField] = []


class EsignSendPreview(SQLModel):
    template_id: int
    template_name: str
    sections: list[EsignSendPreviewSection] = []
    total_fields_count: int = 0
    sender_required_fields_count: int = 0


# ---------------------------------------------------------------------------
# Package schemas
# ---------------------------------------------------------------------------


class EsignPackageCreate(SQLModel):
    name: str | None = None
    template_ids: list[int] | None = None
    template_package_id: int | None = None  # Alternative to template_ids
    entity_type: EsignAgreementEntityType
    entity_id: int = 0
    signers: list[dict]
    field_values: dict[str, dict[str, str]] | None = (
        None  # {template_id_str: {field_id: value}}
    )
    signer_order_mode: EsignSignerOrderMode = EsignSignerOrderMode.sequential


class EsignPackageDocumentInfo(SQLModel):
    agreement_uuid: str
    signer_token: str
    template_name: str
    order: int
    status: str


class EsignPackageAgreementRead(SQLModel):
    id: int
    uuid: UUID
    template_id: int
    template_name: str | None = None
    name: str | None = None
    status: EsignAgreementStatus
    package_order: int
    completed_at: datetime | None = None


class EsignPackageListRead(SQLModel):
    """Package read schema for list/detail/void endpoints — excludes the secret signer_token.

    Use this everywhere except the create response, where the creator needs
    the signing link immediately after creation.
    """

    id: int
    uuid: UUID
    client_id: int
    name: str
    entity_type: EsignAgreementEntityType
    entity_id: int
    signer_name: str
    signer_email: str
    status: EsignPackageStatus
    completed_at: datetime | None = None
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    agreements: list[EsignPackageAgreementRead] = []


class EsignPackageRead(SQLModel):
    id: int
    uuid: UUID
    client_id: int
    name: str
    entity_type: EsignAgreementEntityType
    entity_id: int
    signer_name: str
    signer_email: str
    signer_token: UUID
    status: EsignPackageStatus
    completed_at: datetime | None = None
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    agreements: list[EsignPackageAgreementRead] = []


class EsignPackagePublicRead(SQLModel):
    package_name: str
    signer_name: str
    signer_email: str = ""
    status: str
    documents: list[EsignPackageDocumentInfo]
    current_document_index: int
    total_documents: int
    completed_documents: int


class EsignSigningLinkResponse(SQLModel):
    """Signing link components for an existing package.

    Returned by the dedicated `GET /packages/{id}/signing-link` endpoint
    so authenticated managers can retrieve the signer URL on demand
    without leaking `signer_token` through generic detail/list reads.
    """

    package_uuid: UUID
    signer_token: UUID
    signing_url: str


# ---------------------------------------------------------------------------
# Link-to-entity schemas
# ---------------------------------------------------------------------------


class EsignLinkToEntityRequest(SQLModel):
    """Request to link a completed agreement's PDF to an entity's documents."""

    entity_type: EntityType
    entity_id: int
    document_type: str = "eSign Agreement"


class EsignLinkToEntityResponse(SQLModel):
    """Response after linking an agreement's PDF to an entity."""

    document_id: int
    agreement_id: int
    entity_type: str
    entity_id: int
    message: str


class EsignBulkLinkToEntityResponse(SQLModel):
    """Response after bulk-linking package agreements to an entity."""

    linked_count: int
    skipped_count: int
    total: int
    message: str


# ---------------------------------------------------------------------------
# AI overlay detection schemas
# ---------------------------------------------------------------------------


class OverlayAIDetectRequest(SQLModel):
    """Request body for AI overlay field detection."""

    s3_key: str
    fields_definition: dict | None = None  # Optional hint with field IDs/labels


class OverlayAIDetectResponse(SQLModel):
    """Completed AI overlay field detection result."""

    overlay_config: dict
    detected_fields_count: int
    pages_analyzed: int
    field_summary: dict[str, int] | None = None
    page_dimensions: list[dict[str, float]] | None = None
    field_metadata: dict[str, dict[str, str]] | None = None
    geometry_snap: dict | None = None


class OverlayAIDetectPageProgress(SQLModel):
    """Per-page progress for a running overlay AI detection job."""

    page_index: int
    status: str
    field_count: int | None = None


class OverlayAIDetectJobStatus(SQLModel):
    """Queued/running/finished overlay AI detection job (polled by the editor)."""

    job_id: str
    status: str
    page_count: int = 0
    pages: list[OverlayAIDetectPageProgress] = []
    stage: str | None = None
    message: str | None = None
    current_page_index: int | None = None
    error: str | None = None
    result: OverlayAIDetectResponse | None = None


class OverlayAIConfigResponse(SQLModel):
    """Runtime overlay AI limits (from APP_MAX_AI_DETECT_PAGES)."""

    max_ai_detect_pages: int
    ai_detect_pages_per_batch: int | None = None


class TemplatePdfPagesRequest(SQLModel):
    """Insert or delete a page in a template base PDF stored in S3."""

    s3_key: str
    action: Literal["insert", "delete"]
    page_index: int = Field(ge=0)


class TemplatePdfPagesResponse(SQLModel):
    """Updated PDF location after a page insert/delete."""

    s3_key: str
    page_count: int
    url: str
