"""Pydantic schemas for the Incidents & Case Matters endpoints.

Schema is intentionally aligned with the fields collected by the Incident
drawer on the web app. "Case matter" is the UI name for what the API and
database still call a claim — the wire contract is unchanged.
"""

from datetime import datetime
from decimal import Decimal

from fleetmule_core.models.incident import (
    ClaimEventType,
    ClaimHandling,
    ClaimLiability,
    ClaimStage,
    DriverCondition,
    EstimateKind,
    EstimateStatus,
    IncidentActorKind,
    IncidentAttachmentScope,
    IncidentNoteCategory,
    IncidentSeverity,
    IncidentStatus,
    IncidentTimezone,
    IncidentVehicleRole,
    MatterStepState,
    MatterType,
    OtherParticipantCondition,
    StakeholderRole,
    VehicleCondition,
)
from pydantic import ConfigDict
from sqlmodel import Field, SQLModel

# ─────────────────────────────────────────────────────────────
# Case matters (claims) & Coverage Limits
# ─────────────────────────────────────────────────────────────


class MatterStageStep(SQLModel):
    """One step of a case matter's working workflow."""

    id: str
    stage: ClaimStage
    label: str
    state: MatterStepState = MatterStepState.pending
    custom: bool = False


class MatterTemplateStepRead(SQLModel):
    stage: ClaimStage
    label: str


class MatterTemplateRead(SQLModel):
    """A predefined matter type and the workflow it suggests."""

    value: MatterType
    label: str
    description: str
    handling: ClaimHandling
    steps: list[MatterTemplateStepRead] = []


class IncidentClaimCreate(SQLModel):
    claim_type: str | None = None
    coverage_limit: Decimal | None = None
    #: Seeds the matter's workflow and handling. Unset means the generic
    #: `insurance_claim` template.
    matter_type: MatterType | None = None


class IncidentClaimRead(SQLModel):
    id: int
    incident_id: int
    claim_type: str | None = None
    coverage_limit: Decimal | None = None
    matter_type: MatterType | None = None
    stage: ClaimStage = ClaimStage.intake
    stage_changed_at: datetime | None = None
    stage_plan: list[MatterStageStep] = []
    current_step_id: str | None = None
    liability: ClaimLiability = ClaimLiability.unknown
    handling: ClaimHandling = ClaimHandling.insurance
    deductible_amount: Decimal | None = None
    settlement_amount: Decimal | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ClaimPipelineUpdate(SQLModel):
    """Partial update for a case matter's pipeline state.

    `stage_plan` is sent whole — the client owns step ordering, labels and
    per-step state, and the server normalizes what it receives. `stage` is
    derived from `current_step_id` when that is supplied, so callers should
    move the pointer rather than set the stage directly.
    """

    model_config = ConfigDict(extra="ignore")

    #: The matter's display title. Renaming is a plain field update — the
    #: matter type it was opened under is not implied by the title and stays
    #: put unless `matter_type` is sent too.
    claim_type: str | None = Field(default=None, max_length=200)
    stage: ClaimStage | None = None
    matter_type: MatterType | None = None
    stage_plan: list[MatterStageStep] | None = None
    current_step_id: str | None = None
    liability: ClaimLiability | None = None
    handling: ClaimHandling | None = None
    deductible_amount: Decimal | None = None
    settlement_amount: Decimal | None = None


# ─────────────────────────────────────────────────────────────
# Company-asset vehicles (tractor + trailer)
# ─────────────────────────────────────────────────────────────


class IncidentVehicleCreate(SQLModel):
    vehicle_id: int | None = None
    role: IncidentVehicleRole
    condition: VehicleCondition | None = None
    describe_owner: bool = False
    owner_name: str | None = None
    owner_email: str | None = None
    owner_phone: str | None = None
    owner_address: str | None = None
    owner_city: str | None = None
    owner_state: str | None = None


class IncidentVehicleRead(SQLModel):
    id: int
    incident_id: int
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None
    role: IncidentVehicleRole
    condition: VehicleCondition | None = None
    describe_owner: bool = False
    owner_name: str | None = None
    owner_email: str | None = None
    owner_phone: str | None = None
    owner_address: str | None = None
    owner_city: str | None = None
    owner_state: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ─────────────────────────────────────────────────────────────
# Other Participants (non-company assets)
# ─────────────────────────────────────────────────────────────


class IncidentOtherParticipantCreate(SQLModel):
    asset_description: str | None = None
    condition: OtherParticipantCondition | None = None
    describe_owner: bool = False
    owner_name: str | None = None
    owner_email: str | None = None
    owner_phone: str | None = None
    owner_address: str | None = None
    owner_city: str | None = None
    owner_state: str | None = None


class IncidentOtherParticipantRead(SQLModel):
    id: int
    incident_id: int
    asset_description: str | None = None
    condition: OtherParticipantCondition | None = None
    describe_owner: bool = False
    owner_name: str | None = None
    owner_email: str | None = None
    owner_phone: str | None = None
    owner_address: str | None = None
    owner_city: str | None = None
    owner_state: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ─────────────────────────────────────────────────────────────
# Attachments (S3-backed)
# ─────────────────────────────────────────────────────────────


class IncidentAttachmentRead(SQLModel):
    id: int
    incident_id: int
    note_id: int | None = None
    scope: IncidentAttachmentScope = IncidentAttachmentScope.incident
    s3_key: str
    filename: str
    mime_type: str | None = None
    size_bytes: int | None = None
    description: str | None = None
    uploaded_by_id: int | None = None
    uploaded_at: datetime
    download_url: str | None = None


class IncidentAttachmentUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    filename: str | None = None
    description: str | None = None


# ─────────────────────────────────────────────────────────────
# Adjusters (per-incident)
# ─────────────────────────────────────────────────────────────


class IncidentAdjusterCreate(SQLModel):
    name: str
    company: str | None = None
    email: str | None = None
    phone: str | None = None
    claim_number: str | None = None
    notes: str | None = None


class IncidentAdjusterUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    company: str | None = None
    email: str | None = None
    phone: str | None = None
    claim_number: str | None = None
    notes: str | None = None


class IncidentAdjusterRead(SQLModel):
    id: int
    incident_id: int
    name: str
    company: str | None = None
    email: str | None = None
    phone: str | None = None
    claim_number: str | None = None
    notes: str | None = None
    created_by_id: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ─────────────────────────────────────────────────────────────
# Notes (per-incident, categorized, editable by author)
# ─────────────────────────────────────────────────────────────


class IncidentNoteCreate(SQLModel):
    body: str
    title: str | None = None
    category: IncidentNoteCategory | None = None


class IncidentNoteUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    body: str | None = None
    title: str | None = None
    category: IncidentNoteCategory | None = None


class IncidentNoteRead(SQLModel):
    id: int
    incident_id: int
    title: str | None = None
    body: str
    category: IncidentNoteCategory
    attachments: list[IncidentAttachmentRead] = []
    created_by_id: int | None = None
    created_by_name: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ─────────────────────────────────────────────────────────────
# Parent Incident
# ─────────────────────────────────────────────────────────────


class IncidentBase(SQLModel):
    """Fields shared by Create/Update — all optional on update."""

    incident_datetime: datetime | None = None
    timezone: IncidentTimezone | None = None

    location: str | None = None
    city: str | None = None
    state: str | None = None
    zipcode: str | None = None

    cargo_type: str | None = None
    cargo_condition: VehicleCondition | None = None
    describe_cargo_owner: bool | None = None
    cargo_owner_name: str | None = None
    cargo_owner_email: str | None = None
    cargo_owner_phone: str | None = None
    cargo_owner_address: str | None = None
    cargo_owner_city: str | None = None
    cargo_owner_state: str | None = None
    cargo_note: str | None = None
    description: str | None = None
    sticky_note: str | None = None

    status: IncidentStatus | None = None
    severity: IncidentSeverity | None = None

    driver_id: int | None = None
    driver_condition: DriverCondition | None = None
    co_driver_id: int | None = None
    co_driver_condition: DriverCondition | None = None


class IncidentCreate(IncidentBase):
    incident_datetime: datetime
    incident_number: str | None = None  # auto-generated when omitted

    # Nested collections — replace-all semantics on save.
    # Omit (or pass None) to leave existing children untouched on update;
    # pass `[]` to clear them.
    claims: list[IncidentClaimCreate] | None = None
    vehicles: list[IncidentVehicleCreate] | None = None
    other_participants: list[IncidentOtherParticipantCreate] | None = None


class IncidentUpdate(IncidentBase):
    model_config = ConfigDict(extra="ignore")

    incident_number: str | None = None

    claims: list[IncidentClaimCreate] | None = None
    vehicles: list[IncidentVehicleCreate] | None = None
    other_participants: list[IncidentOtherParticipantCreate] | None = None


class IncidentScanResult(SQLModel):
    """Result of scanning an incident document for auto-fill. No DB writes."""

    incident_date: str | None = None  # YYYY-MM-DD
    incident_time: str | None = None  # 24h HH:MM
    timezone: IncidentTimezone | None = None
    location: str | None = None
    city: str | None = None
    state: str | None = None
    zipcode: str | None = None
    description: str | None = None
    cargo_type: str | None = None
    cargo_condition: VehicleCondition | None = None
    tractor_condition: VehicleCondition | None = None
    trailer_condition: VehicleCondition | None = None
    driver_condition: DriverCondition | None = None
    confidence_score: float = 0.0
    quality_issues: list[str] = []


class IncidentRead(SQLModel):
    id: int
    client_id: int
    incident_number: str

    incident_datetime: datetime
    timezone: IncidentTimezone | None = None

    location: str | None = None
    city: str | None = None
    state: str | None = None
    zipcode: str | None = None

    cargo_type: str | None = None
    cargo_condition: VehicleCondition | None = None
    describe_cargo_owner: bool = False
    cargo_owner_name: str | None = None
    cargo_owner_email: str | None = None
    cargo_owner_phone: str | None = None
    cargo_owner_address: str | None = None
    cargo_owner_city: str | None = None
    cargo_owner_state: str | None = None
    cargo_note: str | None = None
    description: str | None = None
    sticky_note: str | None = None

    status: IncidentStatus
    severity: IncidentSeverity = IncidentSeverity.minor

    driver_id: int | None = None
    driver_name: str | None = None
    driver_condition: DriverCondition | None = None
    co_driver_id: int | None = None
    co_driver_name: str | None = None
    co_driver_condition: DriverCondition | None = None

    tractor_vehicle_id: int | None = None
    tractor_unit_number: str | None = None
    tractor_condition: VehicleCondition | None = None
    trailer_vehicle_id: int | None = None
    trailer_unit_number: str | None = None
    trailer_condition: VehicleCondition | None = None

    claims: list[IncidentClaimRead] = []

    created_by_id: int | None = None
    created_by_name: str | None = None
    created_by_kind: IncidentActorKind = IncidentActorKind.user
    updated_by_id: int | None = None
    updated_by_name: str | None = None
    updated_by_kind: IncidentActorKind | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    resolved_at: datetime | None = None


class IncidentDetailRead(IncidentRead):
    """Full incident detail with all child collections embedded."""

    vehicles: list[IncidentVehicleRead] = []
    other_participants: list[IncidentOtherParticipantRead] = []
    attachments: list[IncidentAttachmentRead] = []
    adjusters: list[IncidentAdjusterRead] = []
    notes: list[IncidentNoteRead] = []


class IncidentSummary(SQLModel):
    """Counts for the dashboard cards on the Incidents page."""

    total_incidents: int = 0
    open_incidents: int = 0
    resolved_incidents: int = 0
    total_claims: int = 0
    total_exposure: float | None = None
    avg_days_to_close: float | None = None


class PresignedMediaUploadRequest(SQLModel):
    filename: str
    content_type: str | None = None


class PresignedMediaUploadResponse(SQLModel):
    upload_url: str
    fields: dict[str, str]
    s3_key: str


# ─────────────────────────────────────────────────────────────
# Claim pipeline children
# ─────────────────────────────────────────────────────────────


class ClaimEventAttachmentCreate(SQLModel):
    filename: str
    mime_type: str | None = None
    size_bytes: int | None = None
    s3_key: str | None = None


class ClaimEventAttachmentRead(SQLModel):
    id: int
    event_id: int
    filename: str
    mime_type: str | None = None
    size_bytes: int | None = None
    s3_key: str | None = None
    download_url: str | None = None


class ClaimEventCreate(SQLModel):
    event_type: ClaimEventType
    occurred_at: datetime | None = None
    body: str | None = None
    payload: dict | None = None
    attachments: list[ClaimEventAttachmentCreate] | None = None


class ClaimEventUpdate(SQLModel):
    """Edit a claim event (notes only; type/timestamps immutable)."""

    model_config = ConfigDict(extra="ignore")

    body: str | None = None
    payload: dict | None = None
    attachments: list[ClaimEventAttachmentCreate] | None = None


class ClaimEventRead(SQLModel):
    id: int
    claim_id: int
    event_type: ClaimEventType
    occurred_at: datetime
    actor_id: int | None = None
    actor_name: str | None = None
    body: str | None = None
    payload: dict = {}
    attachments: list[ClaimEventAttachmentRead] = []
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ClaimStakeholderCreate(SQLModel):
    role: StakeholderRole
    custom_role: str | None = None
    name: str
    company: str | None = None
    phone: str | None = None
    email: str | None = None
    driver_id: int | None = None
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None


class ClaimStakeholderUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    role: StakeholderRole | None = None
    custom_role: str | None = None
    name: str | None = None
    company: str | None = None
    phone: str | None = None
    email: str | None = None
    driver_id: int | None = None
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None


class ClaimStakeholderRead(SQLModel):
    id: int
    claim_id: int
    role: StakeholderRole
    custom_role: str | None = None
    name: str
    company: str | None = None
    phone: str | None = None
    email: str | None = None
    driver_id: int | None = None
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ClaimEstimateCreate(SQLModel):
    kind: EstimateKind
    amount: Decimal
    status: EstimateStatus = EstimateStatus.received
    party: str | None = None
    document_filename: str | None = None
    event_id: int | None = None


class ClaimEstimateUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    kind: EstimateKind | None = None
    amount: Decimal | None = None
    status: EstimateStatus | None = None
    party: str | None = None
    document_filename: str | None = None


class ClaimEstimateRead(SQLModel):
    id: int
    claim_id: int
    event_id: int | None = None
    kind: EstimateKind
    amount: Decimal
    status: EstimateStatus
    party: str | None = None
    document_filename: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ClaimPipelineRead(SQLModel):
    """Aggregated read for the entire pipeline panel."""

    claim: IncidentClaimRead
    events: list[ClaimEventRead] = []
    stakeholders: list[ClaimStakeholderRead] = []
    estimates: list[ClaimEstimateRead] = []


class ClaimNextStepRead(SQLModel):
    action: str
    rationale: str
    priority: str


class ClaimAnalysisRead(SQLModel):
    """Molly's analysis of the claim's activity timeline."""

    summary: str
    key_points: list[str] = []
    next_steps: list[ClaimNextStepRead] = []
    model_spec: str
    generated_at: datetime


# ─────────────────────────────────────────────────────────────
# Activity log
# ─────────────────────────────────────────────────────────────


class IncidentActivityRead(SQLModel):
    """One entry on the incident's activity tab.

    A normalized view over the two stores that each already record part of the
    story — the audit trail (``audit_logs``) and the case-matter timeline
    (``claim_events``) — so the tab reads as a single chronology instead of two
    partial ones.
    """

    #: Stable within a response only; composed as ``"{source}:{row_id}"``
    #: because the three sources have independent id sequences.
    id: str
    source: str
    #: Dotted action string, e.g. ``"incident.updated"`` or
    #: ``"claim.stage_advanced"``.
    action: str
    #: Human-readable one-liner: "Marked the incident resolved".
    summary: str
    occurred_at: datetime

    actor_kind: IncidentActorKind
    actor_id: int | None = None
    actor_name: str | None = None

    #: Set when the entry is about one case matter rather than the incident.
    claim_id: int | None = None
    claim_label: str | None = None

    #: Field-level diff for update entries: ``{field: {"from": …, "to": …}}``.
    changes: dict = {}
    #: Free-form extra context from the underlying row.
    metadata_: dict = {}


class IncidentActivityPage(SQLModel):
    items: list[IncidentActivityRead]
    total: int
    page: int
    size: int
    pages: int
