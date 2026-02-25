from datetime import date, datetime
from typing import Any, Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.fleet_maintenance import (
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


# ──────────────────────────────────────────────
# Odometer Event
# ──────────────────────────────────────────────


class OdometerEventCreate(SQLModel):
    miles: int
    source: OdometerSource = OdometerSource.manual
    source_ref_id: Optional[str] = None


class OdometerEventRead(SQLModel):
    id: int
    vehicle_id: int
    miles: int
    source: OdometerSource
    source_ref_id: Optional[str] = None
    reported_at: datetime
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None


# ──────────────────────────────────────────────
# Maintenance Service Type
# ──────────────────────────────────────────────


class ServiceTypeCreate(SQLModel):
    name: str
    category: ServiceCategory = ServiceCategory.other
    default_interval_miles: Optional[int] = None
    is_active: bool = True


class ServiceTypeRead(SQLModel):
    id: int
    client_id: int
    name: str
    category: ServiceCategory
    default_interval_miles: Optional[int] = None
    is_active: bool
    created_at: Optional[datetime] = None


# ──────────────────────────────────────────────
# PM Schedule schemas
# ──────────────────────────────────────────────


class PMScheduleCreate(SQLModel):
    service_type_id: Optional[int] = None
    service_name: str
    interval_miles: Optional[int] = None
    interval_days: Optional[int] = None
    due_soon_threshold_miles: int = 1000
    last_service_miles: Optional[int] = None
    last_service_date: Optional[date] = None
    next_due_miles: Optional[int] = None
    next_due_date: Optional[date] = None
    status: PMScheduleStatus = PMScheduleStatus.ok
    is_enabled: bool = True


class PMScheduleUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    service_name: Optional[str] = None
    interval_miles: Optional[int] = None
    interval_days: Optional[int] = None
    due_soon_threshold_miles: Optional[int] = None
    last_service_miles: Optional[int] = None
    last_service_date: Optional[date] = None
    next_due_miles: Optional[int] = None
    next_due_date: Optional[date] = None
    status: Optional[PMScheduleStatus] = None
    is_enabled: Optional[bool] = None


class PMScheduleRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    service_type_id: Optional[int] = None
    service_name: str
    interval_miles: Optional[int] = None
    interval_days: Optional[int] = None
    due_soon_threshold_miles: int = 1000
    last_service_miles: Optional[int] = None
    last_service_date: Optional[date] = None
    next_due_miles: Optional[int] = None
    next_due_date: Optional[date] = None
    status: PMScheduleStatus
    is_enabled: bool = True
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    # Enrichment (added at endpoint level)
    service_type_name: Optional[str] = None
    remaining_miles: Optional[int] = None


# ──────────────────────────────────────────────
# Maintenance Record
# ──────────────────────────────────────────────


class MaintenanceRecordCreate(SQLModel):
    service_type_id: Optional[int] = None
    work_order_id: Optional[int] = None
    performed_at: datetime
    odometer_miles: Optional[int] = None
    description: Optional[str] = None
    cost_total: float = 0.0


class MaintenanceRecordRead(SQLModel):
    id: int
    vehicle_id: int
    service_type_id: Optional[int] = None
    work_order_id: Optional[int] = None
    performed_at: datetime
    odometer_miles: Optional[int] = None
    description: Optional[str] = None
    cost_total: float
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None

    # Enrichment
    service_type_name: Optional[str] = None


# ──────────────────────────────────────────────
# Work Order schemas
# ──────────────────────────────────────────────


class WorkOrderCreate(SQLModel):
    title: str
    description: Optional[str] = None
    status: WorkOrderStatus = WorkOrderStatus.open
    priority: WorkOrderPriority = WorkOrderPriority.medium
    source: WorkOrderSource = WorkOrderSource.manual
    assigned_to: Optional[str] = None
    vendor_name: Optional[str] = None
    estimated_cost: Optional[float] = None
    actual_cost: Optional[float] = None
    odometer_at_service: Optional[int] = None


class WorkOrderUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None
    description: Optional[str] = None
    priority: Optional[WorkOrderPriority] = None
    assigned_to: Optional[str] = None
    vendor_name: Optional[str] = None
    estimated_cost: Optional[float] = None
    actual_cost: Optional[float] = None
    odometer_at_service: Optional[int] = None
    resolution_notes: Optional[str] = None


class WorkOrderStatusChange(SQLModel):
    to_status: WorkOrderStatus
    note: Optional[str] = None


class WorkOrderCompleteRequest(SQLModel):
    resolution_notes: Optional[str] = None
    actual_cost: Optional[float] = None


class WorkOrderRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    work_order_number: str
    title: str
    description: Optional[str] = None
    status: WorkOrderStatus
    priority: WorkOrderPriority
    source: WorkOrderSource = WorkOrderSource.manual
    source_ref_id: Optional[str] = None
    assigned_to: Optional[str] = None
    vendor_name: Optional[str] = None
    estimated_cost: Optional[float] = None
    actual_cost: Optional[float] = None
    odometer_at_service: Optional[int] = None
    resolution_notes: Optional[str] = None
    opened_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    # Enrichment
    days_open: Optional[int] = None
    is_overdue: Optional[bool] = None
    vehicle_unit_number: Optional[str] = None


class WorkOrderStatusEventRead(SQLModel):
    id: int
    work_order_id: int
    from_status: Optional[str] = None
    to_status: str
    note: Optional[str] = None
    changed_by: Optional[str] = None
    changed_at: datetime


# ──────────────────────────────────────────────
# Maintenance Alert schemas
# ──────────────────────────────────────────────


class MaintenanceAlertRead(SQLModel):
    id: int
    client_id: int
    type: MaintenanceAlertType
    severity: MaintenanceAlertSeverity
    vehicle_id: Optional[int] = None
    work_order_id: Optional[int] = None
    pm_schedule_id: Optional[int] = None
    title: str
    message: Optional[str] = None
    dedupe_key: str
    is_read: bool
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class MaintenanceAlertUpdate(SQLModel):
    is_read: bool


# ──────────────────────────────────────────────
# DVIR schemas
# ──────────────────────────────────────────────


class DVIRItemCreate(SQLModel):
    item_key: str
    item_label: str
    status: DVIRItemStatus
    comment: Optional[str] = None


class DVIRItemRead(SQLModel):
    id: int
    dvir_id: int
    item_key: str
    item_label: str
    status: DVIRItemStatus
    comment: Optional[str] = None
    created_at: Optional[datetime] = None


class DVIRDefectRead(SQLModel):
    id: int
    client_id: int
    dvir_id: int
    vehicle_id: int
    category: DVIRDefectCategory
    severity: DVIRDefectSeverity
    description: str
    requires_repair: bool
    status: DVIRDefectStatus
    work_order_id: Optional[int] = None
    created_by: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    # Enrichment
    vehicle_unit_number: Optional[str] = None


class DVIRDefectUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: Optional[DVIRDefectStatus] = None
    requires_repair: Optional[bool] = None


class DVIRReportCreate(SQLModel):
    driver_id: Optional[int] = None
    inspection_type: DVIRInspectionType = DVIRInspectionType.pre_trip
    odometer: Optional[int] = None
    location: Optional[str] = None
    notes: Optional[str] = None
    driver_signature: Optional[str] = None
    items: Optional[list[DVIRItemCreate]] = None


class DVIRReportUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: Optional[DVIRStatus] = None
    mechanic_signature: Optional[str] = None
    certified_at: Optional[datetime] = None


class DVIRReportRead(SQLModel):
    id: int
    vehicle_id: int
    client_id: int
    driver_id: Optional[int] = None
    inspection_type: DVIRInspectionType
    overall_condition: DVIROverallCondition = DVIROverallCondition.ok
    status: DVIRStatus
    odometer: Optional[int] = None
    location: Optional[str] = None
    notes: Optional[str] = None
    defects: Optional[list[dict[str, Any]]] = None
    driver_signature: Optional[str] = None
    mechanic_signature: Optional[str] = None
    certified_at: Optional[datetime] = None
    submitted_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    # Enrichment
    vehicle_unit_number: Optional[str] = None
    defect_count: Optional[int] = None


# ──────────────────────────────────────────────
# VIN Decode response
# ──────────────────────────────────────────────


class VINDecodeResult(SQLModel):
    vin: str
    year: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    body_class: Optional[str] = None
    gvwr: Optional[str] = None
    fuel_type: Optional[str] = None
