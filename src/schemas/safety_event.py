from datetime import datetime

from fleetmule_core.models.safety_event import SafetyEventState
from sqlmodel import SQLModel


class SafetyEventRead(SQLModel):
    id: int
    client_id: int
    integration_id: int
    driver_id: int | None = None
    external_event_id: str
    external_driver_id: str | None = None
    event_state: SafetyEventState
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
