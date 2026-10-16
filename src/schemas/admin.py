from datetime import datetime

from fleetmule_core.models.carrier import CarrierLifecycleStatus
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.utils.phone import normalize_e164
from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel

from src.utils.email_address import normalize_email_field


class UserCarrierRef(SQLModel):
    """A carrier a user belongs to, as the admin user table names it."""

    id: int
    name: str
    # Membership rows outlive an archived or deleted carrier, and its members
    # are deactivated with it — so the table says which carrier that was.
    status: CarrierLifecycleStatus = CarrierLifecycleStatus.active


class UserAdminRead(SQLModel):
    id: int
    email: str
    first_name: str
    last_name: str | None = None
    role: str | None = None
    is_active: bool
    created_at: datetime
    has_google_login: bool
    last_active_at: datetime | None = None
    # Surfaced for the admin user table: avatar, linked agent channels, 2FA.
    google_picture: str | None = None
    # Reachable, not merely linked — see ``CarrierMemberRead``. Fill all three
    # with ``utils.telegram_link.telegram_link_fields``.
    has_telegram: bool = False
    telegram_disconnected: bool = False
    telegram_disconnected_reason: str | None = None
    totp_enabled: bool = False
    # By ``user_carrier_roles`` membership, live carriers first. Usually one for
    # a carrier account; platform staff may hold many, or none.
    carriers: list[UserCarrierRef] = []


class UserAdminCreate(SQLModel):
    email: str
    first_name: str
    last_name: str | None = None
    role: SystemRoleEnum
    password: str | None = None
    # Optional per-client custom subscription price (in cents), only meaningful
    # for role ``user`` (a future carrier-owner / "client").  Ignored for other
    # roles.  ``None`` / 0 for an interval means it isn't offered.
    custom_price_cents: int | None = None
    custom_quarterly_price_cents: int | None = None
    custom_annual_price_cents: int | None = None

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: object) -> object:
        # Stored and matched trimmed and lowercased (ENG-1023).
        return normalize_email_field(v)


class UserAdminUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    role: SystemRoleEnum | None = None
    is_active: bool | None = None
    first_name: str | None = None
    last_name: str | None = None
    whatsapp_phone: str | None = None

    @field_validator("whatsapp_phone", mode="before")
    @classmethod
    def normalize_whatsapp_phone(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            return normalize_e164(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


class AdminPasswordResetResponse(SQLModel):
    detail: str


class UserClientAssign(SQLModel):
    client_ids: list[int]
    access_scope: str | None = "full"


class UserClientMembershipRead(SQLModel):
    id: int
    user_id: int
    client_id: int
    access_scope: str
    created_at: datetime


class PlatformStatistics(SQLModel):
    """Aggregate platform-wide statistics for the super admin panel."""

    total_carriers: int
    total_users: int
    total_active_drivers: int
    total_active_vehicles: int


class CarrierUsageLimitRead(SQLModel):
    """Full view of carrier's configurable usage limits."""

    id: int
    carrier_id: int
    molly_credits_limit: int
    document_ai_credits_limit: int
    bulk_intake_count_limit: int
    doc_extraction_count_limit: int
    team_members_limit: int
    mvr_checks_limit: int
    clearinghouse_queries_limit: int
    psp_checks_limit: int
    driver_applications_limit: int
    agreements_signed_limit: int
    document_storage_bytes_limit: int
    document_count_limit: int
    active_drivers_limit: int
    active_vehicles_limit: int
    uc_email_incoming_limit: int
    uc_email_outgoing_limit: int
    uc_sms_incoming_limit: int
    uc_sms_outgoing_limit: int
    uc_call_incoming_minutes_limit: int
    uc_call_outgoing_minutes_limit: int
    uc_call_transcription_minutes_limit: int
    uc_call_summary_credits_limit: int
    uc_conversation_analysis_credits_limit: int
    updated_at: datetime | None = None


class CarrierUsageLimitUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    molly_credits_limit: int | None = Field(default=None, ge=0)
    document_ai_credits_limit: int | None = Field(default=None, ge=0)
    bulk_intake_count_limit: int | None = Field(default=None, ge=0)
    doc_extraction_count_limit: int | None = Field(default=None, ge=0)
    team_members_limit: int | None = Field(default=None, ge=0)
    mvr_checks_limit: int | None = Field(default=None, ge=0)
    clearinghouse_queries_limit: int | None = Field(default=None, ge=0)
    psp_checks_limit: int | None = Field(default=None, ge=0)
    driver_applications_limit: int | None = Field(default=None, ge=0)
    agreements_signed_limit: int | None = Field(default=None, ge=0)
    document_storage_bytes_limit: int | None = Field(default=None, ge=0)
    document_count_limit: int | None = Field(default=None, ge=0)
    active_drivers_limit: int | None = Field(default=None, ge=0)
    active_vehicles_limit: int | None = Field(default=None, ge=0)
    uc_email_incoming_limit: int | None = Field(default=None, ge=0)
    uc_email_outgoing_limit: int | None = Field(default=None, ge=0)
    uc_sms_incoming_limit: int | None = Field(default=None, ge=0)
    uc_sms_outgoing_limit: int | None = Field(default=None, ge=0)
    uc_call_incoming_minutes_limit: int | None = Field(default=None, ge=0)
    uc_call_outgoing_minutes_limit: int | None = Field(default=None, ge=0)
    uc_call_transcription_minutes_limit: int | None = Field(default=None, ge=0)
    uc_call_summary_credits_limit: int | None = Field(default=None, ge=0)
    uc_conversation_analysis_credits_limit: int | None = Field(default=None, ge=0)


class DelinquencyStepRead(SQLModel):
    """A single step in the global delinquency flow."""

    id: int
    position: int
    name: str
    min_balance_cents: int
    max_days: int | None = None
    blocks_charges: bool
    blocks_platform: bool


class DelinquencyStepInput(SQLModel):
    """One step in a flow-replacement payload (order = position)."""

    model_config = ConfigDict(extra="ignore")

    # The step this entry edits. Send it back for every step read from the
    # flow: it is what lets a rename or a reorder keep the same row, and so
    # keep the accounts that are on it. Omit it for a new step.
    id: int | None = Field(default=None, ge=1)
    name: str = Field(min_length=1, max_length=80)
    # Exit threshold in signed cents (negative for the usual below-zero
    # thresholds; positive values are also accepted).
    min_balance_cents: int
    max_days: int | None = Field(default=None, ge=0)
    blocks_charges: bool = False
    blocks_platform: bool = False


class DelinquencyFlowUpdate(SQLModel):
    """Bulk-replace the whole delinquency flow (ordered list of steps)."""

    model_config = ConfigDict(extra="ignore")

    steps: list[DelinquencyStepInput] = Field(min_length=1)


class AuditLogAdminRead(SQLModel):
    """Single audit log entry for the admin audit log viewer."""

    id: int
    actor_user_id: int | None = None
    actor_name: str | None = None
    action: str
    target_type: str
    target_id: str | None = None
    client_id: int | None = None
    metadata_: dict | None = None
    created_at: datetime


class AuditLogAdminPage(SQLModel):
    """Paginated list of audit log entries."""

    items: list[AuditLogAdminRead]
    total: int
    page: int
    size: int
    pages: int


class AuditLogFilterOptions(SQLModel):
    """Distinct values for audit log filter dropdowns."""

    actions: list[str]
    target_types: list[str]


# ---------------------------------------------------------------------------
# Admin Analytics schemas
# ---------------------------------------------------------------------------


class AnalyticsOverview(SQLModel):
    """Enhanced platform-wide metrics including monthly growth and daily activity."""

    total_carriers: int
    total_users: int
    total_active_drivers: int
    total_active_vehicles: int
    new_carriers_this_month: int
    new_users_this_month: int
    new_drivers_this_month: int
    active_users_today: int


class DriverPipelineStage(SQLModel):
    """Driver count for a single status."""

    stage: str
    count: int


class DriverPipelineResponse(SQLModel):
    """Driver counts broken down by status."""

    stages: list[DriverPipelineStage]
    total: int


class ComplianceSummary(SQLModel):
    """Aggregate FMCSA compliance metrics across all carriers."""

    total_inspections: int
    total_violations: int
    total_crashes: int
    oos_violations: int
    carriers_with_inspections: int
    recent_inspections_30d: int


class GrowthDataPoint(SQLModel):
    """Monthly data point for the growth time-series chart."""

    month: str  # e.g. "2026-01"
    carriers: int
    users: int
    drivers: int


class GrowthResponse(SQLModel):
    """Monthly growth time-series for carriers, users, and drivers."""

    data: list[GrowthDataPoint]


# ---------------------------------------------------------------------------
# Carrier automation policy
# ---------------------------------------------------------------------------


class CarrierAutomationPolicyUpdate(SQLModel):
    """Body for PATCH /admin/carriers/{carrier_id}/automation-policy."""

    model_config = ConfigDict(extra="ignore")

    system_automations_pausable: bool


class CarrierAutomationPolicyRead(SQLModel):
    """Response for the carrier automation-policy endpoint."""

    carrier_id: int
    system_automations_pausable: bool


class PspReopenRequest(SQLModel):
    """Support request to clear a driver's PSP so it can be ordered again."""

    model_config = ConfigDict(extra="ignore")

    # Credit the charge for the cleared order back to whoever paid it.
    refund: bool = False
    # Why — kept on the driver's activity and in the audit log.
    notes: str | None = Field(default=None, max_length=500)


class PspReopenResult(SQLModel):
    driver_id: int
    # 0 when no refund was asked for, the order was never charged, or it had
    # already been refunded.
    refunded_cents: int = 0
