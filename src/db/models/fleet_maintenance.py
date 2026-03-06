from datetime import UTC, date, datetime
from typing import Any, Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum

# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────


class PMScheduleStatus(CIEnum):
    ok = "ok"
    due_soon = "due_soon"
    overdue = "overdue"


class WorkOrderStatus(CIEnum):
    open = "open"
    in_progress = "in_progress"
    completed = "completed"
    cancelled = "cancelled"


class WorkOrderPriority(CIEnum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class WorkOrderSource(CIEnum):
    manual = "manual"
    system = "system"
    dvir_defect = "dvir_defect"


class OdometerSource(CIEnum):
    manual = "manual"
    maintenance = "maintenance"


class ServiceCategory(CIEnum):
    oil_change = "oil_change"
    preventive = "preventive"
    repair = "repair"
    other = "other"


class MaintenanceAlertType(CIEnum):
    pm_due_soon = "pm_due_soon"
    pm_overdue = "pm_overdue"
    work_order_urgent = "work_order_urgent"
    work_order_overdue = "work_order_overdue"


class MaintenanceAlertSeverity(CIEnum):
    info = "info"
    warning = "warning"
    critical = "critical"


class DVIRInspectionType(CIEnum):
    pre_trip = "pre_trip"
    post_trip = "post_trip"
    en_route = "en_route"


class DVIRStatus(CIEnum):
    satisfactory = "satisfactory"
    defects_noted = "defects_noted"
    defects_corrected = "defects_corrected"


class DVIROverallCondition(CIEnum):
    ok = "ok"
    defects_found = "defects_found"


class DVIRItemStatus(CIEnum):
    ok = "ok"
    defect = "defect"


class DVIRDefectCategory(CIEnum):
    brakes = "brakes"
    lights = "lights"
    tires = "tires"
    engine = "engine"
    fluids = "fluids"
    electrical = "electrical"
    body = "body"
    coupling = "coupling"
    suspension = "suspension"
    other = "other"


class DVIRDefectSeverity(CIEnum):
    minor = "minor"
    major = "major"
    out_of_service = "out_of_service"


class DVIRDefectStatus(CIEnum):
    open = "open"
    acknowledged = "acknowledged"
    work_order_created = "work_order_created"
    resolved = "resolved"


# ──────────────────────────────────────────────
# Odometer Event
# ──────────────────────────────────────────────


class OdometerEvent(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "odometer_events"

    id: Optional[int] = Field(default=None, primary_key=True)

    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    miles: int = Field(nullable=False)
    source: OdometerSource = Field(default=OdometerSource.manual)
    source_ref_id: Optional[str] = Field(default=None, max_length=255)
    reported_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), nullable=False, sa_type=sa.DateTime(timezone=True)
    )
    created_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )


# ──────────────────────────────────────────────
# Maintenance Service Type
# ──────────────────────────────────────────────


class MaintenanceServiceType(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "maintenance_service_types"

    id: Optional[int] = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    name: str = Field(nullable=False, max_length=100)
    category: ServiceCategory = Field(default=ServiceCategory.other)
    default_interval_miles: Optional[int] = Field(default=None)
    is_active: bool = Field(default=True)


# Default service types seeded per client
DEFAULT_SERVICE_TYPES = [
    {"name": "Oil Change", "category": "oil_change", "default_interval_miles": 25000},
    {
        "name": "Tire Rotation",
        "category": "preventive",
        "default_interval_miles": 50000,
    },
    {
        "name": "Annual DOT Inspection",
        "category": "preventive",
        "default_interval_miles": None,
    },
    {
        "name": "Brake Inspection",
        "category": "preventive",
        "default_interval_miles": 100000,
    },
    {
        "name": "Transmission Service",
        "category": "preventive",
        "default_interval_miles": 150000,
    },
    {
        "name": "Coolant Flush",
        "category": "preventive",
        "default_interval_miles": 100000,
    },
    {
        "name": "Air Filter Replacement",
        "category": "preventive",
        "default_interval_miles": 50000,
    },
    {
        "name": "Fuel Filter Replacement",
        "category": "preventive",
        "default_interval_miles": 50000,
    },
]


# ──────────────────────────────────────────────
# PM Schedule
# ──────────────────────────────────────────────


class PMSchedule(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "pm_schedules"

    id: Optional[int] = Field(default=None, primary_key=True)

    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    service_type_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("maintenance_service_types.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    service_name: str = Field(nullable=False, max_length=200)

    interval_miles: Optional[int] = Field(default=None)
    interval_days: Optional[int] = Field(default=None)
    due_soon_threshold_miles: int = Field(default=1000)

    last_service_miles: Optional[int] = Field(default=None)
    last_service_date: Optional[date] = Field(default=None)

    next_due_miles: Optional[int] = Field(default=None)
    next_due_date: Optional[date] = Field(default=None)

    status: PMScheduleStatus = Field(default=PMScheduleStatus.ok)
    is_enabled: bool = Field(default=True)


# ──────────────────────────────────────────────
# Maintenance Record
# ──────────────────────────────────────────────


class MaintenanceRecord(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "maintenance_records"

    id: Optional[int] = Field(default=None, primary_key=True)

    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    service_type_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("maintenance_service_types.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    work_order_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("work_orders.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    performed_at: datetime = Field(nullable=False, sa_type=sa.DateTime(timezone=True))
    odometer_miles: Optional[int] = Field(default=None)
    description: Optional[str] = Field(default=None)
    cost_total: float = Field(default=0.0)

    created_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )


# ──────────────────────────────────────────────
# Work Order
# ──────────────────────────────────────────────


class WorkOrder(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "work_orders"

    id: Optional[int] = Field(default=None, primary_key=True)

    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    work_order_number: str = Field(
        nullable=False, max_length=50, unique=True, index=True
    )
    title: str = Field(nullable=False, max_length=500)
    description: Optional[str] = Field(default=None)

    status: WorkOrderStatus = Field(default=WorkOrderStatus.open)
    priority: WorkOrderPriority = Field(default=WorkOrderPriority.medium)
    source: WorkOrderSource = Field(default=WorkOrderSource.manual)
    source_ref_id: Optional[str] = Field(default=None, max_length=255)

    assigned_to: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    vendor_name: Optional[str] = Field(default=None, max_length=255)

    estimated_cost: Optional[float] = Field(default=None)
    actual_cost: Optional[float] = Field(default=None)
    odometer_at_service: Optional[int] = Field(default=None)
    resolution_notes: Optional[str] = Field(default=None)

    opened_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), nullable=False, sa_type=sa.DateTime(timezone=True)
    )
    completed_at: Optional[datetime] = Field(default=None, sa_type=sa.DateTime(timezone=True))

    created_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )


# ──────────────────────────────────────────────
# Work Order Status Event (audit trail)
# ──────────────────────────────────────────────


class WorkOrderStatusEvent(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "work_order_status_events"

    id: Optional[int] = Field(default=None, primary_key=True)

    work_order_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("work_orders.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    from_status: Optional[str] = Field(default=None, max_length=50)
    to_status: str = Field(nullable=False, max_length=50)
    note: Optional[str] = Field(default=None)

    changed_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    changed_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), nullable=False, sa_type=sa.DateTime(timezone=True)
    )


# ──────────────────────────────────────────────
# Maintenance Alert
# ──────────────────────────────────────────────


class MaintenanceAlert(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "maintenance_alerts"

    id: Optional[int] = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    type: MaintenanceAlertType = Field(nullable=False)
    severity: MaintenanceAlertSeverity = Field(nullable=False)

    vehicle_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    work_order_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("work_orders.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    pm_schedule_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("pm_schedules.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )

    title: str = Field(nullable=False, max_length=255)
    message: Optional[str] = Field(default=None)
    dedupe_key: str = Field(nullable=False, max_length=255, index=True)
    is_read: bool = Field(default=False)


# ──────────────────────────────────────────────
# DVIR Report
# ──────────────────────────────────────────────


class DVIRReport(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "dvir_reports"

    id: Optional[int] = Field(default=None, primary_key=True)

    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    driver_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    inspection_type: DVIRInspectionType = Field(default=DVIRInspectionType.pre_trip)
    overall_condition: DVIROverallCondition = Field(default=DVIROverallCondition.ok)
    status: DVIRStatus = Field(default=DVIRStatus.satisfactory)

    odometer: Optional[int] = Field(default=None)
    location: Optional[str] = Field(default=None, max_length=255)
    notes: Optional[str] = Field(default=None)

    # Legacy JSON defects field (kept for backward compat)
    defects: Optional[Any] = Field(
        default=None, sa_column=Column(sa.JSON, nullable=True)
    )

    driver_signature: Optional[str] = Field(default=None, max_length=500)
    mechanic_signature: Optional[str] = Field(default=None, max_length=500)
    certified_at: Optional[datetime] = Field(default=None, sa_type=sa.DateTime(timezone=True))
    submitted_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), nullable=False, sa_type=sa.DateTime(timezone=True)
    )


# ──────────────────────────────────────────────
# DVIR Item (individual checklist line item)
# ──────────────────────────────────────────────


class DVIRItem(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "dvir_items"

    id: Optional[int] = Field(default=None, primary_key=True)

    dvir_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("dvir_reports.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    item_key: str = Field(nullable=False, max_length=100)
    item_label: str = Field(nullable=False, max_length=255)
    status: DVIRItemStatus = Field(nullable=False)
    comment: Optional[str] = Field(default=None)


# ──────────────────────────────────────────────
# DVIR Defect (defect tracked from inspection)
# ──────────────────────────────────────────────


class DVIRDefect(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "dvir_defects"

    id: Optional[int] = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    dvir_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("dvir_reports.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    category: DVIRDefectCategory = Field(nullable=False)
    severity: DVIRDefectSeverity = Field(nullable=False)
    description: str = Field(nullable=False)
    requires_repair: bool = Field(default=True)

    status: DVIRDefectStatus = Field(default=DVIRDefectStatus.open)

    work_order_id: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("work_orders.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    created_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
