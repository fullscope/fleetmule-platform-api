from datetime import date, datetime

from pydantic import BaseModel
from sqlmodel import SQLModel

from src.db.models.client import AlertCategory, AlertSeverity, AlertStatus


class AlertRead(SQLModel):
    id: int
    client_id: int
    severity: AlertSeverity
    status: AlertStatus
    category: AlertCategory
    title: str
    message: str
    entity_type: str | None = None
    entity_id: int | None = None
    entity_name: str | None = None
    due_date: datetime | None = None
    resolved_at: datetime | None = None
    resolved_by: str | None = None
    metadata_: dict | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AlertSummary(SQLModel):
    total: int = 0
    critical: int = 0
    warning: int = 0
    info: int = 0


class AlertGenerateResponse(SQLModel):
    generated: int
    updated: int
    total_active: int
    auto_resolved: int = 0


class BasicScoreItem(BaseModel):
    category: str
    category_key: str
    measure: float | None = None
    percentile: float | None = None
    exceeds_threshold: bool = False
    threshold: int = 65
    road_side_inspections: int | None = None
    road_side_violations: int | None = None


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
    created_at: datetime | None = None
    # Fields enriched from raw_payload
    license_number: str | None = None
    license_state: str | None = None
    unit_type_desc: str | None = None
    time_weight: float | None = None
    county_code_state: str | None = None


class ViolationRead(SQLModel):
    id: int
    inspection_id: int
    violation_code: str
    violation_description: str | None = None
    violation_type: str  # "driver" or "vehicle"
    oos_status: bool = False
    basic_category: str | None = None
    severity: int | None = None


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
    vehicle_make: str | None = None
    created_at: datetime | None = None
    # Fields enriched from raw_payload
    city: str | None = None
    light_condition: str | None = None
    weather_condition: str | None = None
    road_surface_condition: str | None = None
    vehicle_license_number: str | None = None
    vehicle_license_state: str | None = None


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
    sync_statuses: list[SyncStatusRead] = []
