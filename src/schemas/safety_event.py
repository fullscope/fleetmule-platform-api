"""Schemas for safety events, period summaries, and evaluation resets."""

from datetime import date, datetime

from fleetmule_core.models.carrier_integration import TelematicsProvider
from fleetmule_core.models.driver_evaluation_reset import EvaluationResetReason
from fleetmule_core.models.driver_safety_score_snapshot import SafetyScorePeriodType
from fleetmule_core.models.safety_event import SafetyEventState
from sqlmodel import Field, SQLModel


class SafetyEventRead(SQLModel):
    id: int
    client_id: int
    integration_id: int
    driver_id: int | None = None
    external_event_id: str
    external_driver_id: str | None = None
    event_state: SafetyEventState
    coached_at: datetime | None = None
    behavior_labels: list[str]
    event_time: datetime
    end_time: datetime | None = None
    created_at_source: datetime
    latitude: float | None = None
    longitude: float | None = None
    address: str | None = None
    max_acceleration_g_force: float | None = None
    speed_mph: float | None = None
    speed_limit_mph: float | None = None
    external_asset_id: str | None = None
    asset_name: str | None = None
    inbox_event_url: str | None = None
    incident_report_url: str | None = None
    media_urls: list[str] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Enriched fields (not stored on SafetyEvent)
    driver_first_name: str | None = None
    driver_last_name: str | None = None
    vehicle_id: int | None = None
    vehicle_unit_number: str | None = None


class SafetyEventSummary(SQLModel):
    total_events: int
    needs_review_count: int
    behavior_counts: dict[str, int]
    last_event_time: str | None = None


class PeriodEventMetrics(SQLModel):
    total_events: int
    needs_review_count: int
    needs_coaching_count: int
    coached_count: int
    behavior_counts: dict[str, int]
    most_common_behavior: str | None = None
    last_event_time: str | None = None


class ScoreSnapshotRead(SQLModel):
    id: int
    provider: TelematicsProvider
    period_type: SafetyScorePeriodType
    period_start: date
    period_end: date
    score: int | None = None
    score_normalized: int | None = None
    harsh_event_count: int | None = None
    hard_accel_count: int | None = None
    hard_brake_count: int | None = None
    hard_corner_count: int | None = None
    coached_event_count: int | None = None
    distance_meters: float | None = None
    time_driven_ms: int | None = None
    is_final: bool
    synced_at: datetime


class EvaluationResetRead(SQLModel):
    id: int
    client_id: int
    driver_id: int
    reset_at: datetime
    reason: EvaluationResetReason
    note: str | None = None
    created_by_user_id: int | None = None
    created_at: datetime | None = None


class EvaluationResetCreate(SQLModel):
    reason: EvaluationResetReason = EvaluationResetReason.coaching
    note: str | None = Field(default=None, max_length=2000)
    #: Optional; defaults to now. Must be timezone-aware ISO-8601 when set.
    reset_at: datetime | None = None


class DriverSafetyPeriodSummary(SQLModel):
    """Events-tab period payload: current window, optional prior, scores, reset."""

    period: str
    period_label: str
    start: datetime
    end: datetime
    current: PeriodEventMetrics
    prior: PeriodEventMetrics | None = None
    prior_label: str | None = None
    score_current: ScoreSnapshotRead | None = None
    score_prior: ScoreSnapshotRead | None = None
    latest_reset: EvaluationResetRead | None = None


class DriverMappingCreate(SQLModel):
    driver_id: int
    external_driver_id: str
    external_driver_name: str | None = None


class DriverMappingRead(SQLModel):
    id: int
    integration_id: int
    driver_id: int
    external_driver_id: str
    external_driver_name: str | None = None
    match_method: str | None = None
    matched_at: datetime | None = None
    matched_by_user_id: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class SyncResult(SQLModel):
    fetched: int
    created: int
    updated: int
    summary: str | None = None


class AutoMatchResult(SQLModel):
    matched: int
    unmatched: int
    unmatched_names: list[str]
    events_backfilled: int = 0


class MediaUrlResponse(SQLModel):
    media_urls: list[str]
    refreshed: bool
