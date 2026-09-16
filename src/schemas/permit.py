import re
from datetime import datetime
from typing import Any

from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitRetryStatus,
    PermitRunSource,
    PermitRunStatus,
    PermitStatus,
    PermitType,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
    model_validator,
)
from sqlmodel import SQLModel

from src.services.permit_failure_public import public_failure_view, scrub_message

_PHONE_RE = re.compile(r"^[\d\s\+\-\(\)\.]{7,32}$")


def _coerce_int_none(v: int | None, default: int = 0) -> int:
    """Return *default* when v is None (NULL from DB); otherwise return v unchanged."""
    return default if v is None else v


class VehiclePermitCreate(SQLModel):
    vehicle_id: int
    permit_type: PermitType
    state_code: str | None = None
    notes: str | None = None


class VehiclePermitUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: PermitStatus | None = None
    permit_number: str | None = None
    state_code: str | None = None
    notes: str | None = None
    cost_cents: int | None = None
    error_message: str | None = None
    acquired_at: datetime | None = None
    expires_at: datetime | None = None
    renewal_due_at: datetime | None = None
    auto_renew: bool | None = None


class VehiclePermitRead(SQLModel):
    id: int
    client_id: int
    vehicle_id: int
    permit_type: PermitType
    state_code: str | None = None
    status: PermitStatus
    acquired_at: datetime | None = None
    expires_at: datetime | None = None
    renewal_due_at: datetime | None = None
    cost_cents: int | None = None
    error_message: str | None = None
    retry_count: int = 0
    permit_number: str | None = None

    @field_validator("retry_count", mode="before")
    @classmethod
    def _coerce_retry_count(cls, v: int | None) -> int:
        # DB column is NOT NULL with default 0, but legacy rows may carry NULL.
        return _coerce_int_none(v, 0)

    @field_validator("error_message", mode="before")
    @classmethod
    def _scrub_error_message(cls, v: str | None) -> str | None:
        # Read straight off the ``VehiclePermit.error_message`` column by
        # SQLModel's ``from_attributes`` — no endpoint code sits between the
        # DB row and this response, so this is the only place to catch a
        # pre-PERM-LEAK-02 value (written from a raw failure detail/title)
        # before it reaches the web app or the AI agent.
        if v is None:
            return v
        return scrub_message(v)

    notes: str | None = None
    document_id: int | None = None
    auto_renew: bool = False
    renewed_from_id: int | None = None
    renewal_triggered_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class PermitsSummary(SQLModel):
    """Per-status permit counts for a carrier.

    One field per ``PermitStatus`` member — a status without one is counted by
    the query and then dropped on the way out, so the totals stop adding up.
    Add a field here whenever a status is added to the enum.
    """

    pending: int = 0
    triggered: int = 0
    in_progress: int = 0
    completed: int = 0
    failed: int = 0
    expired: int = 0
    synced: int = 0
    cancelled: int = 0


class VehicleIrpDataRead(SQLModel):
    id: int
    client_id: int
    vehicle_id: int
    document_id: int | None = None
    irp_account_number: str | None = None
    registered_weight_lbs: int | None = None
    registered_states: list[str] | None = None
    cab_card_number: str | None = None
    effective_date: datetime | None = None
    expiry_date: datetime | None = None
    fleet_number: str | None = None
    usdot_number: str | None = None
    extracted_at: datetime | None = None
    extraction_confidence: float | None = None
    raw_extracted_data: dict[str, Any] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class VehicleIrpDataUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    irp_account_number: str | None = None
    registered_weight_lbs: int | None = None
    registered_states: list[str] | None = None
    cab_card_number: str | None = None
    effective_date: datetime | None = None
    expiry_date: datetime | None = None
    fleet_number: str | None = None
    usdot_number: str | None = None


# ── Owner permit-card pool + per-carrier assignment ────────────────────────────
# Cards are owner-scoped (fleetmule_core.models.user_payment_card.UserPaymentCard),
# stored raw+encrypted for the state permit portals. The owner assigns which card
# each carrier uses (CarrierPermitCard). This is separate from Stripe top-ups.


# The card's own billing address. Required: state permit portals (NM GovHub,
# NY Converge, CA CTC SnapPay) run AVS against it, and a blank field is silently
# skipped by the automation and then rejected by the portal's own validation.
_BILLING_ADDRESS_FIELDS = (
    "billing_address",
    "billing_city",
    "billing_state",
    "billing_zip",
)


class PermitCardCreate(BaseModel):
    card_label: str = Field(..., min_length=1, max_length=255)
    card_holder_name: str = Field(..., min_length=1, max_length=255)
    card_number: str = Field(..., min_length=12, max_length=19)
    card_expiry: str = Field(..., min_length=4, max_length=7)
    card_cvv: str = Field(..., min_length=3, max_length=4)
    billing_address: str = Field(..., min_length=1, max_length=255)
    billing_city: str = Field(..., min_length=1, max_length=128)
    billing_state: str = Field(..., min_length=1, max_length=50)
    billing_zip: str = Field(..., min_length=1, max_length=10)
    billing_email: EmailStr | None = None
    billing_phone: str | None = Field(default=None, max_length=32)

    @field_validator("card_number", mode="before")
    @classmethod
    def _strip_card_number(cls, v: object) -> object:
        if isinstance(v, str):
            return v.replace(" ", "").replace("-", "")
        return v

    @field_validator(*_BILLING_ADDRESS_FIELDS, mode="before")
    @classmethod
    def _require_billing_address(cls, v: object) -> object:
        if v is None or not str(v).strip():
            raise ValueError("must not be blank")
        return str(v).strip()

    @field_validator("billing_phone", mode="before")
    @classmethod
    def _validate_billing_phone(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = str(v).strip()
        if not v:
            return None
        if not _PHONE_RE.match(v):
            raise ValueError(
                "billing_phone must contain only digits, spaces, +, -, (, ), . "
                "and be between 7 and 32 characters"
            )
        return v


class PermitCardUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    card_label: str | None = Field(default=None, max_length=255)
    card_holder_name: str | None = Field(default=None, max_length=255)
    billing_address: str | None = Field(default=None, max_length=255)
    billing_city: str | None = Field(default=None, max_length=128)
    billing_state: str | None = Field(default=None, max_length=50)
    billing_zip: str | None = Field(default=None, max_length=10)
    billing_email: EmailStr | None = None
    billing_phone: str | None = Field(default=None, max_length=32)
    is_active: bool | None = None

    @field_validator(*_BILLING_ADDRESS_FIELDS, mode="before")
    @classmethod
    def _billing_address_not_clearable(cls, v: object) -> object:
        """Reject blanking a billing-address field on an existing card.

        Field validators only run for keys actually present in the payload, so
        an omitted field still means "leave unchanged" — but sending null or an
        empty string is an attempt to clear a required field.
        """
        if v is None or not str(v).strip():
            raise ValueError("must not be blank")
        return str(v).strip()

    @field_validator("billing_phone", mode="before")
    @classmethod
    def _validate_billing_phone(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = str(v).strip()
        if not v:
            return None
        if not _PHONE_RE.match(v):
            raise ValueError(
                "billing_phone must contain only digits, spaces, +, -, (, ), . "
                "and be between 7 and 32 characters"
            )
        return v


class PermitCardRead(BaseModel):
    """A permit card in the owner's pool (never exposes raw PAN/CVV)."""

    id: int
    card_label: str
    card_holder_name: str
    card_last_four: str
    billing_address: str | None = None
    billing_city: str | None = None
    billing_state: str | None = None
    billing_zip: str | None = None
    billing_email: str | None = None
    billing_phone: str | None = None
    is_active: bool = True
    created_at: datetime | None = None


class PermitCardAssignmentRead(BaseModel):
    """Which permit card a carrier the owner owns uses.

    ``card_id`` is the operator's explicit choice (None = no choice made). The
    ``effective_*`` fields are the card that will actually be charged, which
    differs from the choice whenever the fallback kicks in — so the settings UI
    can never imply a card that permit runs will not use.
    """

    carrier_id: int
    carrier_name: str
    card_id: int | None = None
    effective_card_id: int | None = None
    effective_card_label: str | None = None
    effective_card_last_four: str | None = None
    # True when no usable explicit assignment exists and the carrier is riding
    # the owner's first pool card.
    is_fallback: bool = False
    # True when ``card_id`` points at a card that is gone or unusable — the
    # operator's choice is no longer being honoured and needs re-picking.
    assignment_is_stale: bool = False


class PermitCardAssignmentUpdate(BaseModel):
    card_id: int | None = None


class AssignedPermitCardRead(BaseModel):
    """The card a specific carrier will use for permit purchases (masked).

    ``is_fallback`` is True when the carrier has no usable explicit assignment
    and is riding the oldest card in the owner's pool. All fields are null when
    the owner has no permit cards at all.
    """

    card_id: int | None = None
    card_label: str | None = None
    card_last_four: str | None = None
    is_fallback: bool = False


# ── Portal interaction schemas ─────────────────────────────────────────────────


class PortalInfoRead(SQLModel):
    """Portal metadata returned by the registry."""

    name: str
    permit_type: PermitType
    capabilities: list[str]
    access_mode: str
    cost_model: str
    renewal_days: int | None = None
    investigated: bool


class PortalVehicleRead(SQLModel):
    """Vehicle record returned by a portal's list_vehicles."""

    vin: str | None = None
    unit_number: str | None = None
    plate_number: str | None = None
    registered_state: str | None = None
    model_year: str | int | None = None
    make: str | None = None
    combined_gross_weight: str | int | None = None
    activity_date: str | None = None
    portal_guid: str | None = None  # The portal's internal ID for this vehicle


class SyncResultRead(SQLModel):
    """Result of a portal sync operation."""

    task_id: str
    status: str  # "dispatched"
    message: str

    @field_validator("message", mode="before")
    @classmethod
    def _scrub_message(cls, v: str) -> str:
        return scrub_message(v) if isinstance(v, str) else v


class PermitTaskStatusResponse(SQLModel):
    """Status of an async permit portal task.

    ``result`` is always the user-safe view — the endpoint builds it with
    ``public_task_result``/``public_failure_view`` before this model ever
    sees it, and the validator below re-applies the same projection as a
    second, defense-in-depth pass so this schema can never ship
    ``suggested_action``/``evidence``/``screenshot_url``/``s3_key``/a
    ``linear_issue*`` key/raw exception text even if a future caller
    constructs this model from an unsanitized dict.
    """

    task_id: str
    status: str  # PENDING, STARTED, SUCCESS, FAILURE, RETRY
    result: dict | None = None

    @field_validator("result", mode="before")
    @classmethod
    def _sanitize_result(cls, v: dict | None) -> dict | None:
        if v is None or not isinstance(v, dict):
            return v
        from src.services.permit_failure_public import public_task_result

        return public_task_result(v)


class SchedulePermitRetryRequest(SQLModel):
    """Body for POST /portal/retries — the failure modal's retry offer.

    ``permit_type`` used to be a defaulted query param on this POST (silently
    falling back to ``PermitType.oregon`` if the caller forgot it) — a
    footgun on a mutating endpoint. It is now a required body field.

    ``task_id`` (required) is the Celery task id of the failed run this
    retry is for — the web client already has it (it dispatched the run and
    polled ``GET /portal/task/{task_id}`` for the result). The endpoint
    re-fetches that task's own result and requires the *worker's* verdict
    (``failure.retry_eligible is True``) before scheduling anything — see
    ``schedule_permit_retry`` in ``permit_portal.py``. ``failure_category``/
    ``failure_title`` are no longer authoritative for eligibility (a client
    could send any string); they are superseded by the values read off the
    task's own failure summary and kept here only as an optional legacy
    hint for older callers.
    """

    vehicle_id: int
    permit_type: PermitType
    task_id: str
    # Minutes to wait before running the request again. The UI offers 30; the
    # service clamps anything outside its own sane bounds.
    delay_minutes: int = 30
    # Legacy/optional — see class docstring. Not used to decide eligibility;
    # the server derives the persisted category/title from the task's own
    # failure summary instead.
    failure_category: str | None = None
    failure_title: str | None = None


class PermitRetryJobRead(SQLModel):
    """A scheduled second attempt at a permit request."""

    id: int
    client_id: int
    vehicle_id: int
    permit_type: PermitType
    status: PermitRetryStatus
    scheduled_for: datetime
    dispatched_at: datetime | None = None
    # Set once the sweep hands the job to the permits worker. The web client
    # watches this task to deliver the retry's outcome.
    celery_task_id: str | None = None
    requested_by: int | None = None
    source_failure_category: str | None = None
    source_failure_title: str | None = None
    created_at: datetime | None = None

    @field_validator("source_failure_title", mode="before")
    @classmethod
    def _scrub_source_failure_title(cls, v: str | None) -> str | None:
        return scrub_message(v) if isinstance(v, str) else v


class PermitDocumentDispatchRead(SQLModel):
    """The 202 from ``get_permit_document``.

    Its own model rather than the shared ``SyncResultRead``: acquisition is
    the only portal operation with a persisted run behind it, so it is the
    only one that can answer "already running" or name a ``run_id``. Widening
    the shared model would advertise both to every other operation that
    returns it — cancellation, credential checks, inventory sync — none of
    which can ever populate them.
    """

    #: The run's Celery task, to poll with ``get_permit_task_status``. Absent
    #: on ``already_running`` when the existing run has not reached a worker
    #: yet — there is no task to poll, and an empty string would be passed to
    #: ``get_permit_task_status`` as though there were, whatever the prose
    #: here says. Use ``run_id`` and ``list_permit_runs`` in that case.
    task_id: str | None = None
    #: ``dispatched`` — this call started a run.
    #: ``already_running`` — a request for the same vehicle and portal was
    #: already in flight, so nothing new was sent and this describes that run.
    status: str
    message: str
    #: The persisted run, listed by ``list_permit_runs`` until it finishes.
    run_id: int | None = None


class PermitRunRead(SQLModel):
    """A permit-acquisition run that is still in flight.

    A deliberate projection rather than the row. The row carries a full
    failure payload — screenshots, portal HTML, a Linear issue reference —
    that no caller renders, and a tool result is re-read by a model on every
    later turn of the conversation, so shipping the whole record is paid over
    and over rather than once.

    The outcome fields are absent for the same reason rather than by
    oversight: only active runs are ever returned, and an active run has no
    outcome yet. An endpoint that returns finished runs would need its own,
    wider model.
    """

    id: int
    client_id: int
    vehicle_id: int
    permit_type: PermitType
    status: PermitRunStatus
    source: PermitRunSource
    is_retry: bool = False
    celery_task_id: str | None = None
    requested_by: int | None = None
    # When the worker picked it up; null while it is still queued.
    started_at: datetime | None = None
    # When it was asked for — the "requested at" the permit page shows.
    created_at: datetime | None = None


class AddVehicleToPortalRequest(SQLModel):
    """Request to add a vehicle to a state portal."""

    vehicle_id: int
    # Portal-specific overrides (optional — defaults from Vehicle model)
    unit_number: str | None = None
    plate_number: str | None = None
    registered_state: str | None = None
    combined_gross_weight: int | None = None


class RemoveVehicleFromPortalRequest(SQLModel):
    """Request to cancel a vehicle's permit on a state portal.

    Identify the vehicle in whichever way the caller already can. ``vehicle_id``
    is the cheap path — the VIN is read from the fleet record server-side.

    ``portal_vehicle_guid`` is optional for every portal. New Mexico, Oregon
    and New York match on the VIN and use it only as a secondary probe, so
    requiring it would push callers through an inventory scan (a multi-minute
    browser job on those three) to satisfy a field their automation ignores.
    Kentucky does select the row by its own id, but the endpoint reads that
    from the last inventory sync and only refuses when no sync has ever stored
    one — which portals need it is driven by
    ``PortalInfo.removal_requires_portal_guid``, not a name check here.

    At least one of ``vehicle_id`` or ``vin`` must be given.
    """

    vehicle_id: int | None = None
    vin: str | None = None
    # Kentucky's own vehicle GUID; on the VIN-keyed portals this carries the
    # unit number instead, used as a fallback when the VIN match misses.
    portal_vehicle_guid: str | None = None

    @model_validator(mode="after")
    def _require_an_identifier(self) -> "RemoveVehicleFromPortalRequest":
        if self.vehicle_id is None and not (self.vin or "").strip():
            raise ValueError(
                "Provide vehicle_id or vin to identify the vehicle to cancel."
            )
        return self


class GetPermitDocumentRequest(SQLModel):
    """Request to fetch a permit document from a portal for a specific vehicle."""

    vehicle_id: int


class CarrierPermitConfigRead(SQLModel):
    id: int
    client_id: int
    permit_type: PermitType
    credential_id: int | None = None
    config_data: dict
    is_active: bool
    # True once the linked credential has been verified against the portal;
    # reset to False whenever the linked credential changes. Managed
    # server-side (verify worker / update endpoint) — not user-settable.
    credential_verified: bool = False
    auto_sync: bool
    sync_interval_minutes: int
    last_sync_at: datetime | None = None
    last_sync_status: str | None = None
    last_sync_error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("last_sync_error", mode="before")
    @classmethod
    def _scrub_last_sync_error(cls, v: str | None) -> str | None:
        # Read straight off the DB column — no endpoint sits between it and
        # this response, so this is the only sanitization point for a
        # pre-PERM-LEAK-02 value written from a raw failure detail.
        return scrub_message(v) if isinstance(v, str) else v


class CarrierPermitConfigCreate(SQLModel):
    permit_type: PermitType
    credential_id: int | None = None
    config_data: dict = {}
    is_active: bool = True
    auto_sync: bool = False
    sync_interval_minutes: int = 60


class CarrierPermitConfigUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    credential_id: int | None = None
    config_data: dict | None = None
    is_active: bool | None = None
    auto_sync: bool | None = None
    sync_interval_minutes: int | None = None


# ── Inventory-fetch schemas (full portal pull + saved snapshot) ────────────────


class StartInventoryFetchRequest(SQLModel):
    """Body for POST /portal/inventory/fetch — the confirm-modal options."""

    # Raise an in-app alert for the requester when the run finishes
    # (the "Show alert once it is completed" checkbox).
    notify_on_complete: bool = False


class PermitInventoryFetchRead(SQLModel):
    """A "fetch inventory" run — status, progress, and outcome."""

    id: int
    client_id: int
    permit_type: PermitType
    status: PermitFetchStatus
    celery_task_id: str | None = None
    notify_on_complete: bool = False
    requested_by: int | None = None
    cancel_requested: bool = False
    total_count: int = 0
    processed_count: int = 0
    matched_count: int = 0
    document_count: int = 0
    # One-line, user-facing headline for a failed run.
    error_message: str | None = None
    # The public failure view (see ``public_failure_view``) for a failed
    # run — what the UI renders in its permit failure modal, and what an
    # agent tool result carries. Null on runs that did not fail. The DB
    # column behind this (``PermitInventoryFetch.failure_summary``) still
    # stores the FULL ``PermitFailureSummary.to_dict()`` — evidence,
    # suggested_action, screenshot_url, all of it — for internal use; the
    # model_validator below is what stands between that column and this
    # response.
    failure_summary: dict | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @model_validator(mode="after")
    def _sanitize_failure_fields(self) -> "PermitInventoryFetchRead":
        if self.error_message is not None:
            self.error_message = scrub_message(self.error_message)
        if self.failure_summary is not None:
            self.failure_summary = public_failure_view(
                self.failure_summary, permit_type=self.permit_type
            )
        return self


class PermitPortalVehicleRead(SQLModel):
    """One unit from the last fetch snapshot, with fleet-match info."""

    id: int
    fetch_id: int
    permit_type: PermitType
    vin: str | None = None
    unit_number: str | None = None
    plate_number: str | None = None
    registered_state: str | None = None
    model_year: str | None = None
    make: str | None = None
    portal_guid: str | None = None
    document_id: int | None = None
    matched_vehicle_id: int | None = None
    # Unit number of the matched fleet vehicle (by VIN), if any. Lets the UI show
    # the carrier's own unit number instead of the portal's for matched units.
    matched_unit_number: str | None = None
    # Type of the matched fleet vehicle. The screen's reverse count
    # (``fleet_tractors_missing``) is tractors only, so the UI needs this to
    # say how many of the "in fleet" rows are trailers and make the two agree.
    matched_vehicle_type: str | None = None
    is_matched: bool = False


class PermitInventorySnapshotRead(SQLModel):
    """The persisted inventory for a portal: the latest run + its units."""

    fetch: PermitInventoryFetchRead | None = None
    vehicles: list[PermitPortalVehicleRead] = []
    # Reverse view: active fleet tractors (trailers excluded) and how many of
    # them are absent from this portal snapshot (i.e. missing from the permits).
    fleet_tractors_total: int = 0
    fleet_tractors_missing: int = 0
