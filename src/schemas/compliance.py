from datetime import date, datetime
from typing import Literal, Self

from fleetmule_core.integrations.fmcsa.fmcsa_constants import get_violation_description
from fleetmule_core.models.carrier import (
    AlertAcknowledgmentAction,
    AlertSeverity,
    AlertStatus,
)
from fleetmule_core.models.dispute import DisputeStatus
from fleetmule_core.schemas.compliance import BasicScoreItem
from fleetmule_core.services import compliance_service
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlmodel import SQLModel

#: Whether the installed ``fleetmule-core`` carries ENG-776's acknowledgment
#: rules: dispatch-blocking alerts that acknowledging never hides, the 7-day
#: hide window, and one-click re-acknowledgment with the last note. Before it,
#: ``AlertRead`` reports every alert as hideable with no hide date and no last
#: acknowledgment, and the re-acknowledge route answers 503. Delete it, and
#: ``requires_eng776_core`` in ``tests/conftest.py``, with the pin bump past
#: that release — the same commit regenerates
#: ``docs/molly-query/COLUMN-REVIEW.md``, which gains the two note-date columns.
ACK_RULES_IN_CORE = hasattr(compliance_service, "reacknowledge_alert")


def _clean_note(value: str | None) -> str | None:
    """Strip a note, so whitespace alone counts as no note."""
    return value.strip() if isinstance(value, str) else value


class AlertAcknowledgmentRead(SQLModel):
    id: int
    alert_id: int
    action: AlertAcknowledgmentAction
    note: str | None = None
    # On an acknowledgment, when the note was first written; earlier than
    # ``created_at`` on a one-click re-acknowledgment that reused it. Null on
    # reopens, comments and rows from before the date was kept — read
    # ``created_at`` there.
    note_written_at: datetime | None = None
    actor_user_id: int | None = None
    actor_name: str | None = None
    severity_at_action: AlertSeverity | None = None
    created_at: datetime | None = None


class AlertRead(SQLModel):
    id: int
    client_id: int
    severity: AlertSeverity = AlertSeverity.warning
    status: AlertStatus = AlertStatus.active
    category: str
    title: str
    message: str
    entity_type: str | None = None
    entity_id: int | None = None
    entity_name: str | None = None
    due_date: datetime | None = None
    resolved_at: datetime | None = None
    resolved_by: str | None = None
    acknowledged_at: datetime | None = None
    acknowledged_by_user_id: int | None = None
    acknowledged_by_name: str | None = None
    acknowledgment_note: str | None = None
    acknowledgment_note_written_at: datetime | None = None
    acknowledged_severity: AlertSeverity | None = None
    metadata_: dict | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Derived from the fields above on every response, never read from input.
    # True for an unresolved expired dispatch-blocking item: acknowledging
    # records that the fleet manager was informed and leaves it active. A
    # resolved alert blocks nothing, so clients need no status guard of their own.
    dispatch_blocking: bool = False
    # When the scan next reopens a hidden alert unless it gets worse first;
    # null unless ``status`` is acknowledged.
    hidden_until: datetime | None = None
    # The newest acknowledgment with a note, from the history. Filled by the
    # routes that load it (the list, and every acknowledge / reopen response);
    # what a returning alert shows, and the note re-acknowledging reuses.
    last_acknowledgment: AlertAcknowledgmentRead | None = None

    @field_validator("severity", mode="before")
    @classmethod
    def _coerce_severity(cls, v: AlertSeverity | str | None) -> AlertSeverity:
        # DB column has a server default (warning); coerce NULL legacy rows.
        return AlertSeverity.warning if v is None else v

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v: AlertStatus | str | None) -> AlertStatus:
        # DB column has a server default (active); coerce NULL legacy rows.
        return AlertStatus.active if v is None else v

    @model_validator(mode="after")
    def _derive_acknowledgment_state(self) -> Self:
        # fm-core's rules read only category, severity, due date, status and
        # acknowledged_at, which this schema carries under the same names.
        if ACK_RULES_IN_CORE:
            self.dispatch_blocking = (
                self.status != AlertStatus.resolved
                and compliance_service.is_dispatch_blocking(self)
            )
            self.hidden_until = compliance_service.acknowledgment_hidden_until(self)
        return self


class AlertSummary(SQLModel):
    """Counts for the alert dashboard widget and list tabs.

    ``total`` and the per-severity counts cover **active** alerts only, which
    is what the "needs attention" surfaces mean. ``acknowledged`` is reported
    alongside so the Acknowledged tab can show a badge without a second call.
    """

    total: int = 0
    critical: int = 0
    warning: int = 0
    info: int = 0
    acknowledged: int = 0
    # entity_type ("driver" | "vehicle" | "carrier") -> count of active alerts.
    by_entity_type: dict[str, int] = {}


class AlertGenerateResponse(SQLModel):
    generated: int
    updated: int
    total_active: int
    auto_resolved: int = 0


class AlertAcknowledge(BaseModel):
    """Body for acknowledging a single alert. Every acknowledgment keeps a
    reason, so the note is required and whitespace alone is refused."""

    model_config = ConfigDict(extra="ignore")

    note: str = Field(min_length=1, max_length=2000)

    _strip_note = field_validator("note", mode="before")(_clean_note)


class AlertReopen(BaseModel):
    """Body for reopening an acknowledged alert; the reason is optional."""

    model_config = ConfigDict(extra="ignore")

    note: str | None = Field(default=None, max_length=2000)


class AlertBulkAcknowledge(BaseModel):
    """Body for acknowledging many alerts at once with one shared, required
    note."""

    model_config = ConfigDict(extra="ignore")

    alert_ids: list[int] = Field(min_length=1, max_length=200)
    note: str = Field(min_length=1, max_length=2000)

    _strip_note = field_validator("note", mode="before")(_clean_note)


class AlertComment(BaseModel):
    """Body for adding a comment to an alert without changing its status."""

    model_config = ConfigDict(extra="ignore")

    note: str = Field(min_length=1, max_length=2000)


class AlertBulkAcknowledgeResponse(SQLModel):
    """Result of a bulk acknowledge — partial success is expected.

    A concurrent compliance scan can resolve some of the selected alerts
    between the list request and this one, so each rejected alert is reported
    individually instead of failing the whole batch.
    """

    acknowledged: list[AlertRead] = []
    skipped: list[dict] = []


class CarrierSafetyOverview(BaseModel):
    safety_rating: str | None = None
    safety_rating_date: str | None = None
    entity_status: str | None = None
    authority_status: str | None = None
    operation_classification: str | None = None
    total_drivers: int | None = None
    total_power_units: int | None = None
    iss_score: str | None = None
    mcs150_date: str | None = None
    mcs150_mileage: int | None = None
    mcs150_outdated: str | None = None
    out_of_service_date: str | None = None
    driver_oos_rate_national_average: str | None = None
    vehicle_oos_rate_national_average: str | None = None
    iss_recommendation: str | None = None
    iss_recommendation_reason: str | None = None

    # ISS-CSA inspection value, 1–100 (FMCSA/Volpe ISS-CSA algorithm, Figure 1).
    # A priority value, not a percentile — see docs/iss_algorithm.pdf.
    iss_numeric: int | None = None
    iss_threshold: int | None = None
    iss_band: Literal["inspect", "optional", "pass"] | None = None
    iss_band_label: str | None = None
    iss_band_meaning: str | None = None
    iss_exceeds_threshold: bool | None = None


class OutOfServiceTier(BaseModel):
    """One OOS tier (vehicle/driver/hazmat) against its own national average."""

    tier_key: Literal["vehicle", "driver", "hazmat"]
    label: str
    rate: float | None = None
    national_average: float | None = None
    above_national_average: bool | None = None
    oos_count: int | None = None
    # The rate's denominator. 0 means never inspected in this tier, in which
    # case `rate` is null rather than 0.0 — see fleetmule-core's mapping.
    inspection_count: int | None = None


class ComplianceBasicsResponse(BaseModel):
    basic_scores: list[BasicScoreItem] = []
    inspections_total: int | None = None
    inspections_vehicle_oos_rate: float | None = None
    inspections_driver_oos_rate: float | None = None
    crashes_total: int | None = None
    crashes_fatal: int | None = None
    crashes_injury: int | None = None
    crashes_tow: int | None = None
    carrier_overview: CarrierSafetyOverview | None = None
    source: Literal["fmcsa", "socrata_sms", "computed", "mixed"] | None = None
    sms_snapshot_date: str | None = None
    oos_tiers: list[OutOfServiceTier] = []


class BasicPercentileScore(BaseModel):
    """One BASIC percentile row from SearchMule (null percentile → 0)."""

    category: str
    category_key: str
    percentile: float
    threshold: int
    exceeds_threshold: bool


class ComplianceBasicsPercentilesResponse(BaseModel):
    """Async companion to ``/basics`` — SearchMule percentile overlay.

    Fetched separately so the slow upstream (often 3–4s) does not block
    measure cards. Frontend merges these onto ``BasicScoreItem`` rows.
    """

    basics: list[BasicPercentileScore] = []
    source: str | None = None
    snapshot_month: str | None = None
    available: bool = False


class InspectionRead(SQLModel):
    id: int
    report_number: str
    inspection_date: date
    state: str | None = None
    level: int | None = None
    level_description: str | None = None
    vin: str | None = None
    vin2: str | None = None
    vehicle_make: str | None = None
    vehicle_type: str | None = None
    oos_vehicle: bool = False
    oos_driver: bool = False
    hazmat: bool = False
    total_violations_count: int = 0
    vehicle_violations_count: int = 0
    driver_violations_count: int = 0
    oos_total: int = 0
    fmcsa_inspection_id: str | None = None
    # Sum of severity × SMS time weight across all violations on this inspection.
    total_severity_weight: int = 0

    @field_validator("oos_vehicle", "oos_driver", "hazmat", mode="before")
    @classmethod
    def _coerce_bool_flags(cls, v: bool | None) -> bool:
        # DB columns may have NULL in legacy rows; coerce to False.
        return False if v is None else v

    @field_validator(
        "total_violations_count",
        "vehicle_violations_count",
        "driver_violations_count",
        "oos_total",
        mode="before",
    )
    @classmethod
    def _coerce_violation_counts(cls, v: int | None) -> int:
        # DB columns have server defaults of 0; coerce NULL legacy rows.
        return 0 if v is None else v

    created_at: datetime | None = None
    # Fields enriched from raw_payload
    # NOTE: license_number/license_state are always None with current FMCSA
    # Socrata data — those datasets do not include driver CDL fields.
    license_number: str | None = None
    license_state: str | None = None
    unit_type_desc: str | None = None
    time_weight: float | None = None
    county_code_state: str | None = None
    # Location & context
    location_desc: str | None = None
    shipper_name: str | None = None
    insp_facility: str | None = None  # decoded: "Fixed" or "Roadside"
    post_acc_ind: bool | None = None
    traffic_enf: bool | None = None
    # Timing
    insp_start_time: str | None = None
    insp_end_time: str | None = None
    # Vehicle weight
    gross_comb_veh_wt: int | None = None
    # Unit 2 (trailer) details
    unit_type_desc2: str | None = None
    unit_make2: str | None = None
    unit_license2: str | None = None
    unit_license_state2: str | None = None
    unit_decal_number: str | None = None
    # Per-BASIC violation breakdowns (from SMS Input dataset)
    unsafe_viol: int | None = None
    fatigued_viol: int | None = None
    dr_fitness_viol: int | None = None
    subt_alcohol_viol: int | None = None
    vh_maint_viol: int | None = None
    hm_viol: int | None = None
    # Linking fields
    driver_id: int | None = None
    vehicle_id: int | None = None
    link_method: str | None = None
    linked_at: datetime | None = None
    notes: str | None = None
    # When a person accepted that this inspection stays unlinked; the "not yet
    # linked" warning leaves it out. Null also at a fleetmule-core pin that
    # predates the column, which reads as "not acknowledged" — the old count.
    link_acknowledged_at: datetime | None = None
    # Denormalized display fields (populated via JOIN)
    driver_name: str | None = None
    vehicle_unit_number: str | None = None
    # True if this inspection has an associated dispute, keyed off the
    # dispute's durable snapshot inspection_id (survives violation pruning).
    has_dispute: bool = False
    # Primary dispute for list/detail display. When several disputes share an
    # inspection, the active one (open / under_review / awaiting_response /
    # escalated) wins; among that pool, newest ``opened_at`` wins.
    dispute_id: int | None = None
    dispute_status: DisputeStatus | None = None
    dispute_opened_at: datetime | None = None
    dispute_due_date: date | None = None
    dispute_lawyer_name: str | None = None
    dispute_count: int = 0
    # True if at least one document is attached to this inspection.
    has_documents: bool = False
    # Number of documents attached to this inspection.
    document_count: int = 0


class InspectionKpiStats(SQLModel):
    """Trailing-window inspection KPIs (clean rate uses exact Appendix A BASIC).

    Isolated from CSA / BASIC measure scoring. See
    ``fleetmule_core.services.sms_clean_rate`` and
    ``docs/inspection-clean-rate-2yr-window.md``.
    """

    window_days: int = 730
    as_of: date
    cutoff_date: date
    inspections_total: int = 0
    clean_count: int = 0
    clean_rate: int | None = None
    oos_count: int = 0


class InspectionUpdate(SQLModel):
    """Update inspection notes."""

    model_config = ConfigDict(extra="ignore")

    notes: str | None = None


class InspectionDriverAssign(SQLModel):
    """Assign/unassign a driver to an inspection."""

    driver_id: int  # The driver ID to link


class InspectionVehicleAssign(SQLModel):
    """Assign/unassign a vehicle to an inspection."""

    vehicle_id: int  # The vehicle ID to link


class InspectionLinkAcknowledgement(BaseModel):
    """Inspections to acknowledge as staying unlinked, or to clear.

    At most 2000, the inspections list's own row cap, so everything one page
    lists fits in one call.
    """

    model_config = ConfigDict(extra="ignore")

    inspection_ids: list[int] = Field(min_length=1, max_length=2000)


class InspectionLinkAcknowledgementResult(BaseModel):
    """The requested inspections and their acknowledgement afterwards."""

    inspection_ids: list[int]
    acknowledged: bool


class LinkingResultRead(SQLModel):
    """Result of auto-linking."""

    driver_linked: int = 0
    vehicle_linked: int = 0
    unlinked: int = 0


class ViolationRead(SQLModel):
    id: int
    inspection_id: int
    violation_code: str
    violation_description: str | None = None
    violation_type: str = ""  # "driver" or "vehicle"
    oos_status: bool = False
    basic_category: str | None = None
    severity: int | None = None
    citation_number: str | None = None
    unit_number: str | None = None  # "Driver", "Tractor", or "Trailer"

    @field_validator("violation_type", mode="before")
    @classmethod
    def _coerce_violation_type(cls, v: str | None) -> str:
        # Column is a plain str; coerce NULL to empty string on legacy rows.
        return "" if v is None else v

    @model_validator(mode="after")
    def _fill_missing_description(self) -> Self:
        # Legacy sync rows may lack descriptions when the code was absent from
        # VIOLATION_CODE_DESCRIPTIONS at ingest time. Fill from the catalog on
        # read so the UI does not show "No description available".
        if not self.violation_description and self.violation_code:
            self.violation_description = get_violation_description(self.violation_code)
        return self


class CrashRead(SQLModel):
    id: int
    report_number: str
    crash_date: date
    state: str | None = None
    fatalities: int = 0
    injuries: int = 0
    tow_away: bool = False
    hazmat_released: bool = False
    vehicle_vin: str | None = None

    @field_validator("tow_away", "hazmat_released", mode="before")
    @classmethod
    def _coerce_crash_bools(cls, v: bool | None) -> bool:
        # DB columns have server defaults of False; coerce NULL legacy rows.
        return False if v is None else v

    vehicle_make: str | None = None
    created_at: datetime | None = None
    # Fields enriched from raw_payload
    city: str | None = None
    light_condition: str | None = None
    weather_condition: str | None = None
    road_surface_condition: str | None = None
    vehicle_license_number: str | None = None
    vehicle_license_state: str | None = None
    # Decoded condition strings (from numeric IDs)
    light_condition_decoded: str | None = None
    weather_condition_decoded: str | None = None
    road_surface_condition_decoded: str | None = None
    vehicle_configuration: str | None = None
    cargo_body_type: str | None = None
    # Additional context
    report_time: str | None = None
    location: str | None = None
    agency: str | None = None
    vehicles_in_accident: int | None = None
    crash_event_seq_id_desc: str | None = None
    federal_recordable: bool | None = None
    truck_bus_ind: str | None = None


class CarrierProfileRead(SQLModel):
    id: int
    email_address: str | None = None
    phone: str | None = None
    fax: str | None = None
    cell_phone: str | None = None
    company_officer_1: str | None = None
    company_officer_2: str | None = None
    legal_name: str | None = None
    dba_name: str | None = None
    mailing_street: str | None = None
    mailing_city: str | None = None
    mailing_state: str | None = None
    mailing_zip: str | None = None
    mailing_country: str | None = None
    phy_street: str | None = None
    phy_city: str | None = None
    phy_state: str | None = None
    phy_zip: str | None = None
    phy_country: str | None = None
    total_drivers: int | None = None
    total_power_units: int | None = None
    hmflag: str | None = None
    mcs150_mileage: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class InsuranceRecordRead(SQLModel):
    id: int
    coverage_type: str
    insurance_carrier_name: str | None = None
    policy_surety_number: str | None = None
    coverage_from: date | None = None
    coverage_to: date | None = None
    effective_date: date | None = None
    cancellation_date: date | None = None
    coverage_amount: int | None = None
    coverage_amount_str: str | None = None
    status: str | None = None
    created_at: datetime | None = None


class SyncStatusRead(SQLModel):
    data_type: str
    last_synced_at: datetime | None = None
    record_count: int = 0
    status: str
    error_message: str | None = None


class SyncResponse(SQLModel):
    status: str  # "synced", "partial", "failed"
    inspections: dict | None = None
    violations: dict | None = None
    crashes: dict | None = None
    basics: dict | None = None
    carrier_profile: dict | None = None
    insurance: dict | None = None
    linking: dict | None = None
    sync_statuses: list[SyncStatusRead] = []


# ---------------------------------------------------------------------------
# #6 — Manual inspection entry
# ---------------------------------------------------------------------------


class ManualViolationCreate(BaseModel):
    """A single violation to include with a manually-entered inspection."""

    violation_code: str
    violation_description: str | None = None
    violation_type: Literal["driver", "vehicle"] = "vehicle"
    oos_status: bool = False
    basic_category: str | None = None
    severity: int | None = None
    citation_number: str | None = None
    unit_number: str | None = None


class ManualInspectionCreate(BaseModel):
    """Payload for creating a manual (non-FMCSA-synced) inspection record.

    The ``report_number`` field acts as the de-dup key: if the same
    report_number already exists for this carrier (even one created by an
    FMCSA sync), the endpoint returns 409 Conflict instead of creating a
    duplicate.
    """

    report_number: str
    inspection_date: date
    state: str | None = None
    level: int | None = None
    level_description: str | None = None
    vin: str | None = None
    vehicle_make: str | None = None
    vehicle_type: str | None = None
    oos_vehicle: bool = False
    oos_driver: bool = False
    hazmat: bool = False
    driver_id: int | None = None
    vehicle_id: int | None = None
    notes: str | None = None
    violations: list[ManualViolationCreate] = []


class ScannedViolation(BaseModel):
    """A violation read off a scanned report, shaped for the manual-entry form.

    ``violation_code`` is None when the row printed no federal code, and
    ``violation_type`` when its unit column could not be read: the form asks
    the person rather than guessing.
    """

    violation_code: str | None = None
    violation_description: str | None = None
    violation_type: Literal["driver", "vehicle"] | None = None
    unit_number: str | None = None
    oos_status: bool = False
    citation_number: str | None = None
    # From SMS Appendix A by code, never from the model.
    basic_category: str | None = None
    severity: int | None = None


class ScannedCitation(BaseModel):
    """A traffic citation read off a scanned ticket."""

    citation_number: str | None = None
    violation_date: date | None = None
    state: str | None = None
    statute: str | None = None
    description: str | None = None
    court_name: str | None = None
    court_date: date | None = None


class InspectionScanResult(BaseModel):
    """What a scan read, for the manual-inspection form to prefill. Saves nothing.

    The inspection fields mirror ``ManualInspectionCreate``. ``oos_driver`` and
    ``oos_vehicle`` are None when no inspection report was read (a ticket on its
    own says nothing about them). ``usdot_mismatch`` is true when the documents
    name a USDOT number other than this carrier's.
    """

    report_number: str | None = None
    inspection_date: date | None = None
    state: str | None = None
    level: int | None = None
    level_description: str | None = None
    vin: str | None = None
    vehicle_make: str | None = None
    vehicle_type: str | None = None
    oos_vehicle: bool | None = None
    oos_driver: bool | None = None
    hazmat: bool | None = None
    violations: list[ScannedViolation] = []
    citations: list[ScannedCitation] = []
    usdot_number: str | None = None
    usdot_mismatch: bool = False
    quality_issues: list[str] = []
    confidence_score: float = 0.0


# ---------------------------------------------------------------------------
# #8 — Inspection CSA impact detail
# ---------------------------------------------------------------------------


class ViolationWithBasic(BaseModel):
    """Violation enriched with its BASIC category and OOS indicator."""

    id: int
    violation_code: str
    violation_description: str | None = None
    violation_type: str
    oos_status: bool = False
    basic_category: str | None = None
    severity: int | None = None
    citation_number: str | None = None
    unit_number: str | None = None

    @model_validator(mode="after")
    def _fill_missing_description(self) -> Self:
        if not self.violation_description and self.violation_code:
            self.violation_description = get_violation_description(self.violation_code)
        return self


class InspectionCsaImpact(BaseModel):
    """CSA impact summary for a single inspection.

    Surfaces which BASIC categories are affected, OOS indicators, and
    the linked driver so the frontend can show "this inspection affects
    BASIC X" without extra round-trips.
    """

    inspection_id: int
    inspection_date: date
    report_number: str
    state: str | None = None
    oos_driver: bool = False
    oos_vehicle: bool = False
    driver_id: int | None = None
    driver_name: str | None = None
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None
    violations: list[ViolationWithBasic] = []
    # Distinct BASIC categories affected by this inspection (derived from violations)
    affected_basics: list[str] = []
    # True if any violation is OOS
    has_oos_violation: bool = False
    # Total OOS violations count
    oos_violation_count: int = 0
    is_manual: bool = False


# ---------------------------------------------------------------------------
# #9 — CSA score prediction / trend
# ---------------------------------------------------------------------------


class BasicTrendWindow(BaseModel):
    """Time-weighted score for one BASIC category in a given look-back window.

    The full algorithm is in ``_compute_basic_trend`` (compliance.py).
    Summary:
      1. Filter violations whose inspection_date falls within the window.
      2. Linear recency weight per violation:
           weight = max(0.01, 1.0 - days_ago / window_days)
         (most-recent ~1.0; oldest in window floored at 0.01).
      3. weighted_score = sum(effective_severity * weight) / window_months
         (normalised to a monthly rate for comparability across window sizes).
      4. Trend: compare first-half vs second-half weighted sums.
         second_half / first_half >= 1.10 → "worsening";
         <= 0.90 → "improving"; else → "stable".
    """

    window_months: int  # 6, 9, or 12
    weighted_score: float
    raw_violation_count: int
    oos_count: int
    trend: Literal["improving", "stable", "worsening"]
    projected_score: (
        float  # simple linear extrapolation: score + (slope * window_months/2)
    )


class BasicCsaTrend(BaseModel):
    """Per-BASIC trend summary across multiple look-back windows."""

    basic_category: str
    windows: list[BasicTrendWindow] = []


class CsaTrendResponse(BaseModel):
    """Response for GET /compliance/csa-trend.

    Returns per-BASIC time-weighted scores and projections for 6/9/12-month
    windows.  Data is computed on-the-fly from stored violations; no ML model
    or extra tables are needed.
    """

    carrier_id: int
    computed_at: datetime
    basics: list[BasicCsaTrend] = []


# ---------------------------------------------------------------------------
# BASIC measure monthly prediction (SMS aging + clean Level-1 inspections)
# ---------------------------------------------------------------------------


class BasicPredictionAssumptions(BaseModel):
    """Assumptions used for the local SMS BASIC trajectory forecast."""

    no_new_violations: bool = True
    power_units_unchanged: bool = True
    clean_level1_inspection_per_month: bool = True
    months_ahead: int = 12


class BasicPredictionMonth(BaseModel):
    """One monthly SMS snapshot in the BASIC prediction timeline."""

    offset_months: int
    snap_date: date
    basics: list[BasicScoreItem] = []


class BasicPredictionResponse(BaseModel):
    """Response for POST /compliance/basics/predict (deprecated)."""

    carrier_id: int
    computed_at: datetime
    assumptions: BasicPredictionAssumptions
    months: list[BasicPredictionMonth] = []


# ---------------------------------------------------------------------------
# BASIC measure trajectory (SearchMule SMS profile projection)
# ---------------------------------------------------------------------------


class BasicsTrajectoryPoint(BaseModel):
    """One SMS release on the trajectory — the current one, or one projected.

    Measures only. The upstream's projected percentiles are estimates against
    the current release's peer group, so they are not reported here.
    """

    snapshot_date: date
    """SMS release date the measures describe."""

    projected: bool
    """False for the current (published) release, true for every later one."""

    measures: dict[str, float] = {}
    """Measure keyed by BASIC ``category_key``. A BASIC with no measure is absent."""


class BasicsTrajectoryResponse(BaseModel):
    """Response for GET /compliance/basics/trajectory.

    ``available`` is false — with an empty ``points`` list and a 200 — when
    SearchMule holds no SMS profile for the carrier's DOT.
    """

    carrier_id: int
    source: str = "searchmule"
    snapshot_date: date | None = None
    """The current release the projection starts from."""

    assumption: str | None = None
    """What the projection assumes, as the source states it."""

    points: list[BasicsTrajectoryPoint] = []
    """Oldest first; the first point is the current release."""

    available: bool = False


# ---------------------------------------------------------------------------
# BASIC measure history (published SMS month-end measures)
# ---------------------------------------------------------------------------


class BasicMeasureHistoryPoint(BaseModel):
    """One calendar month of published SMS measures.

    Measures only. The upstream month-end history carries a percentile on its
    newest row alone, so there is no percentile series to report here.
    """

    period: str
    """Calendar month as ``YYYY-MM``."""

    snapshot_date: date | None = None
    """Month-end date the measures were published for; ``None`` for a gap month."""

    measures: dict[str, float] = {}
    """Measure keyed by BASIC ``category_key``. Empty for a gap month."""


class BasicsMeasureHistoryResponse(BaseModel):
    """Response for GET /compliance/basics/history.

    ``available`` is false — with an empty ``points`` list and a 200 — when no
    source has history for the carrier. When CarrierOK is the missing one a
    refresh is enqueued, so the same request a minute later may succeed.
    """

    carrier_id: int
    window_months: int
    points: list[BasicMeasureHistoryPoint] = []

    source: str | None = None
    """Which upstream answered. Diagnostic — surfaces should read
    ``provenance`` rather than matching on a vendor name."""

    provenance: Literal["published", "computed"] | None = None
    """Narrower than core, deliberately: ``basics_history_window`` types these
    as plain ``str``, so this schema is the enforcement point for that
    constant. A third provenance added core-side surfaces here as a 500
    ``ResponseValidationError`` rather than a degraded field — add it to this
    Literal in the same change. ``test_source_constants_are_stable`` pins the
    pair core-side.

    ``published`` = FMCSA's own measures, relayed. ``computed`` = re-derived
    from FMCSA inputs by a third party, and must be labelled as such: the two
    are on the same scale but will not always agree, and they label months by
    different conventions, so a series of one kind is never comparable
    month-for-month against the other."""

    available: bool = False


# ---------------------------------------------------------------------------
# Per-VIN BASIC impact (CAB VINS-style numerator contribution)
# ---------------------------------------------------------------------------


class VinBasicImpactItem(BaseModel):
    """Weighted severity contribution of one VIN across BASIC categories."""

    vin: str
    vehicle_id: int | None = None
    impacts: dict[str, float] = {}
    total: float = 0.0
    inspection_count: int = 0


class BasicsByVinResponse(BaseModel):
    """Response for GET /compliance/basics/by-vin."""

    carrier_id: int
    snap_date: date
    window_months: int = 24
    vins: list[VinBasicImpactItem] = []


class DocumentSlotCountsRead(SQLModel):
    """OK / missing / expired required-document slots for one entity group."""

    ok: int = 0
    missing: int = 0
    expired: int = 0
    required_slots: int = 0
    active_units: int = 0
    ok_percent: int = 0


class DocumentStatusSummary(SQLModel):
    """Fleet-wide document-status dashboard (GET /compliance/documents/summary)."""

    carrier_name: str
    drivers: DocumentSlotCountsRead
    vehicles: DocumentSlotCountsRead
