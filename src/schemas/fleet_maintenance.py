from datetime import date, datetime
from typing import Any

from fleetmule_core.models.fleet_maintenance import (
    DVIRDefectCategory,
    DVIRDefectSeverity,
    DVIRDefectStatus,
    DVIRInspectionType,
    DVIRItemStatus,
    DVIROverallCondition,
    DVIRStatus,
    MaintenanceAlertSeverity,
    MaintenanceAlertType,
    OdometerSource,
    PMScheduleStatus,
    ServiceCategory,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
)
from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel

# ──────────────────────────────────────────────
# Odometer Event
# ──────────────────────────────────────────────


class OdometerEventCreate(SQLModel):
    miles: int
    source: OdometerSource = OdometerSource.manual
    source_ref_id: str | None = None


class OdometerEventRead(SQLModel):
    id: int
    vehicle_id: int
    miles: int
    source: OdometerSource
    source_ref_id: str | None = None
    reported_at: datetime
    created_by: int | None = None
    created_at: datetime | None = None


# ──────────────────────────────────────────────
# Maintenance Service Type
# ──────────────────────────────────────────────


class ServiceTypeCreate(SQLModel):
    name: str
    category: ServiceCategory = ServiceCategory.other
    default_interval_miles: int | None = None
    is_active: bool = True


class ServiceTypeRead(SQLModel):
    id: int
    client_id: int
    name: str
    category: ServiceCategory
    default_interval_miles: int | None = None
    is_active: bool
    created_at: datetime | None = None


# ──────────────────────────────────────────────
# PM Schedule schemas
# ──────────────────────────────────────────────


#: Postgres INTEGER, the width of every mileage and interval column.
_PG_INT_MAX = 2_147_483_647


def _strip(v: object) -> object:
    return v.strip() if isinstance(v, str) else v


# ``service_name`` is VARCHAR(200). ``status`` is still accepted so existing
# callers keep validating, but it is derived: core recomputes it on every write.
class PMScheduleCreate(SQLModel):
    service_type_id: int | None = None
    service_name: str = Field(min_length=1, max_length=200)
    interval_miles: int | None = Field(default=None, gt=0, le=_PG_INT_MAX)
    interval_days: int | None = Field(default=None, gt=0, le=36500)
    due_soon_threshold_miles: int = Field(default=1000, ge=0, le=_PG_INT_MAX)
    last_service_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    last_service_date: date | None = None
    next_due_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    next_due_date: date | None = None
    status: PMScheduleStatus = PMScheduleStatus.ok
    is_enabled: bool = True

    @field_validator("service_name", mode="before")
    @classmethod
    def _strip_service_name(cls, v: object) -> object:
        return _strip(v)


class PMScheduleUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    service_name: str | None = Field(default=None, min_length=1, max_length=200)
    interval_miles: int | None = Field(default=None, gt=0, le=_PG_INT_MAX)
    interval_days: int | None = Field(default=None, gt=0, le=36500)
    due_soon_threshold_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    last_service_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    last_service_date: date | None = None
    next_due_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    next_due_date: date | None = None
    status: PMScheduleStatus | None = None
    is_enabled: bool | None = None

    @field_validator("service_name", mode="before")
    @classmethod
    def _strip_service_name(cls, v: object) -> object:
        return _strip(v)


class PMScheduleRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    service_type_id: int | None = None
    service_name: str
    interval_miles: int | None = None
    interval_days: int | None = None
    due_soon_threshold_miles: int = 1000
    last_service_miles: int | None = None
    last_service_date: date | None = None
    next_due_miles: int | None = None
    next_due_date: date | None = None
    status: PMScheduleStatus
    is_enabled: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None

    # Enrichment (added at endpoint level)
    service_type_name: str | None = None
    remaining_miles: int | None = None


# ──────────────────────────────────────────────
# Maintenance Record
# ──────────────────────────────────────────────


class MaintenanceRecordCreate(SQLModel):
    service_type_id: int | None = None
    work_order_id: int | None = None
    performed_at: datetime
    odometer_miles: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    description: str | None = None
    cost_total: float = Field(default=0.0, ge=0)


class MaintenanceRecordRead(SQLModel):
    id: int
    vehicle_id: int
    service_type_id: int | None = None
    work_order_id: int | None = None
    performed_at: datetime
    odometer_miles: int | None = None
    description: str | None = None
    cost_total: float = 0.0
    created_by: int | None = None
    created_at: datetime | None = None

    # Enrichment
    service_type_name: str | None = None

    @field_validator("cost_total", mode="before")
    @classmethod
    def _coerce_cost_total(cls, v: float | None) -> float:
        # Legacy rows may have NULL in this column; coerce to 0.0.
        return 0.0 if v is None else v


# ──────────────────────────────────────────────
# Work Order schemas
# ──────────────────────────────────────────────


class WorkOrderCreate(SQLModel):
    title: str
    description: str | None = None
    status: WorkOrderStatus = WorkOrderStatus.open
    priority: WorkOrderPriority = WorkOrderPriority.medium
    source: WorkOrderSource = WorkOrderSource.manual
    assigned_to: str | None = None
    vendor_name: str | None = None
    estimated_cost: float | None = None
    actual_cost: float | None = None
    odometer_at_service: int | None = None


class WorkOrderUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    title: str | None = None
    description: str | None = None
    priority: WorkOrderPriority | None = None
    assigned_to: str | None = None
    vendor_name: str | None = None
    estimated_cost: float | None = None
    actual_cost: float | None = None
    odometer_at_service: int | None = None
    resolution_notes: str | None = None


class WorkOrderStatusChange(SQLModel):
    to_status: WorkOrderStatus
    note: str | None = None


class WorkOrderCompleteRequest(SQLModel):
    resolution_notes: str | None = None
    actual_cost: float | None = None


class WorkOrderRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    work_order_number: str
    title: str
    description: str | None = None
    status: WorkOrderStatus
    priority: WorkOrderPriority
    source: WorkOrderSource = WorkOrderSource.manual
    source_ref_id: str | None = None
    assigned_to: str | None = None
    vendor_name: str | None = None
    estimated_cost: float | None = None
    actual_cost: float | None = None
    odometer_at_service: int | None = None
    resolution_notes: str | None = None
    opened_at: datetime | None = None
    completed_at: datetime | None = None
    created_by: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    # Enrichment
    days_open: int | None = None
    is_overdue: bool | None = None
    vehicle_unit_number: str | None = None


class WorkOrderStatusEventRead(SQLModel):
    id: int
    work_order_id: int
    from_status: str | None = None
    to_status: str
    note: str | None = None
    changed_by: int | None = None
    changed_at: datetime


# ──────────────────────────────────────────────
# Maintenance Alert schemas
# ──────────────────────────────────────────────


class MaintenanceAlertRead(SQLModel):
    id: int
    client_id: int
    type: MaintenanceAlertType
    severity: MaintenanceAlertSeverity
    vehicle_id: int | None = None
    work_order_id: int | None = None
    pm_schedule_id: int | None = None
    title: str
    message: str | None = None
    dedupe_key: str
    is_read: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("is_read", mode="before")
    @classmethod
    def _coerce_is_read(cls, v: bool | None) -> bool:
        # Legacy rows may have NULL; coerce to False (unread).
        return False if v is None else v


class MaintenanceAlertUpdate(SQLModel):
    is_read: bool


# ──────────────────────────────────────────────
# DVIR schemas
# ──────────────────────────────────────────────


class DVIRItemCreate(SQLModel):
    item_key: str
    item_label: str
    status: DVIRItemStatus
    comment: str | None = None


class DVIRItemRead(SQLModel):
    id: int
    dvir_id: int
    item_key: str
    item_label: str
    status: DVIRItemStatus
    comment: str | None = None
    created_at: datetime | None = None


class DVIRDefectRead(SQLModel):
    id: int
    client_id: int
    dvir_id: int
    vehicle_id: int
    category: DVIRDefectCategory
    severity: DVIRDefectSeverity
    description: str
    requires_repair: bool = True
    status: DVIRDefectStatus
    work_order_id: int | None = None
    created_by: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    # Enrichment
    vehicle_unit_number: str | None = None

    @field_validator("requires_repair", mode="before")
    @classmethod
    def _coerce_requires_repair(cls, v: bool | None) -> bool:
        # Model default is True; legacy NULL rows coerce to True (assume repair needed).
        return True if v is None else v


class DVIRDefectUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: DVIRDefectStatus | None = None
    requires_repair: bool | None = None


class DVIRReportCreate(SQLModel):
    driver_id: int | None = None
    inspection_type: DVIRInspectionType = DVIRInspectionType.pre_trip
    odometer: int | None = Field(default=None, ge=0, le=_PG_INT_MAX)
    location: str | None = None
    notes: str | None = None
    driver_signature: str | None = None
    items: list[DVIRItemCreate] | None = None


class DVIRReportUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: DVIRStatus | None = None
    mechanic_signature: str | None = None
    certified_at: datetime | None = None


class DVIRReportRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    driver_id: int | None = None
    inspection_type: DVIRInspectionType
    overall_condition: DVIROverallCondition = DVIROverallCondition.ok
    status: DVIRStatus
    odometer: int | None = None
    location: str | None = None
    notes: str | None = None
    defects: list[dict[str, Any]] | None = None
    driver_signature: str | None = None
    mechanic_signature: str | None = None
    certified_at: datetime | None = None
    submitted_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    # Enrichment
    vehicle_unit_number: str | None = None
    driver_name: str | None = None
    defect_count: int | None = None


# ──────────────────────────────────────────────
# VIN Decode response
# ──────────────────────────────────────────────


class VINDecodeResult(SQLModel):
    """The decoded fields the add-vehicle form and the fleet agent read.

    These names are not vPIC's — it calls the same things ``ModelYear``,
    ``BodyClass`` and ``FuelTypePrimary`` — so each is mapped by hand.
    ``extra="forbid"`` keeps that honest: a vPIC key passed straight in used to
    be dropped in silence, which is how ``model_year`` returned a null year.
    """

    model_config = ConfigDict(extra="forbid")  # type: ignore[assignment]

    vin: str
    # An int like every other year in the fleet schema; the handler parses
    # vPIC's string so callers do not have to.
    year: int | None = None
    make: str | None = None
    model: str | None = None
    body_class: str | None = None
    gvwr: str | None = None
    fuel_type: str | None = None
