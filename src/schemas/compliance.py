from datetime import date, datetime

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
