from datetime import UTC, datetime
from math import floor

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.fleet_maintenance import (
    DEFAULT_SERVICE_TYPES,
    DVIRDefect,
    DVIRDefectStatus,
    DVIRItem,
    DVIROverallCondition,
    DVIRReport,
    DVIRStatus,
    MaintenanceAlert,
    MaintenanceAlertSeverity,
    MaintenanceAlertType,
    MaintenanceRecord,
    MaintenanceServiceType,
    OdometerEvent,
    OdometerSource,
    PMSchedule,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderSource,
    WorkOrderStatus,
    WorkOrderStatusEvent,
)
from sqlmodel import func, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DVIRReportDep,
    PMScheduleDep,
    VehicleDep,
    WorkOrderDep,
    require_permission,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.fleet_maintenance import (
    DVIRDefectRead,
    DVIRDefectUpdate,
    DVIRItemRead,
    DVIRReportCreate,
    DVIRReportRead,
    DVIRReportUpdate,
    MaintenanceAlertRead,
    MaintenanceAlertUpdate,
    MaintenanceRecordCreate,
    MaintenanceRecordRead,
    OdometerEventCreate,
    OdometerEventRead,
    PMScheduleCreate,
    PMScheduleRead,
    PMScheduleUpdate,
    ServiceTypeCreate,
    ServiceTypeRead,
    VINDecodeResult,
    WorkOrderCompleteRequest,
    WorkOrderCreate,
    WorkOrderRead,
    WorkOrderStatusChange,
    WorkOrderStatusEventRead,
    WorkOrderUpdate,
)

logger = structlog.get_logger()

# Routes nested under /clients/{client_id}/vehicles
vehicle_router = APIRouter()

# Routes nested under /clients/{client_id}
client_router = APIRouter()

# Top-level routes (no client nesting)
vin_router = APIRouter()

# In-memory VIN decode cache: {vin: (result, cached_at)}
_vin_cache: dict[str, tuple[VINDecodeResult, datetime]] = {}
_VIN_CACHE_TTL_SECONDS = 86400  # 24 hours

# Valid work order status transitions
_WO_VALID_TRANSITIONS: dict[str, list[str]] = {
    "open": ["in_progress", "cancelled"],
    "in_progress": ["completed", "cancelled"],
    "completed": [],
    "cancelled": [],
}

# Map DVIR item keys to defect categories
_DVIR_CATEGORY_MAP: dict[str, str] = {
    "brakes": "brakes",
    "lights": "lights",
    "tires": "tires",
    "horn": "electrical",
    "mirrors": "body",
    "steering": "suspension",
    "windshield": "body",
    "coupling": "coupling",
    "suspension": "suspension",
    "exhaust": "engine",
    "fluids": "fluids",
    "fuel": "engine",
    "electrical": "electrical",
    "body": "body",
    "emergency": "other",
}

# Map defect severity to work order priority
_SEVERITY_TO_PRIORITY: dict[str, str] = {
    "out_of_service": "critical",
    "major": "high",
    "minor": "medium",
}

# Default DVIR checklist template
DEFAULT_DVIR_CHECKLIST = [
    {"key": "brakes", "label": "Brakes"},
    {"key": "lights", "label": "Lights & Reflectors"},
    {"key": "tires", "label": "Tires & Wheels"},
    {"key": "horn", "label": "Horn"},
    {"key": "mirrors", "label": "Mirrors"},
    {"key": "steering", "label": "Steering"},
    {"key": "windshield", "label": "Windshield & Wipers"},
    {"key": "coupling", "label": "Coupling Devices"},
    {"key": "suspension", "label": "Suspension"},
    {"key": "exhaust", "label": "Exhaust System"},
    {"key": "fluids", "label": "Fluids (Oil, Coolant, etc.)"},
    {"key": "fuel", "label": "Fuel System"},
    {"key": "electrical", "label": "Electrical Systems"},
    {"key": "body", "label": "Body & Frame"},
    {"key": "emergency", "label": "Emergency Equipment"},
]


# ══════════════════════════════════════════════
# Odometer Events
# ══════════════════════════════════════════════


@vehicle_router.post(
    "/{vehicle_id}/odometer",
    response_model=OdometerEventRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def record_odometer(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: OdometerEventCreate,
):
    if data.miles < 0:
        raise HTTPException(status_code=400, detail="Miles must be non-negative")

    if vehicle.odometer_miles is not None and data.miles <= vehicle.odometer_miles:
        raise HTTPException(
            status_code=400,
            detail="New mileage must be higher than current mileage",
        )

    event = OdometerEvent(
        vehicle_id=vehicle.id,
        miles=data.miles,
        source=data.source,
        source_ref_id=data.source_ref_id,
        reported_at=datetime.now(UTC),
        created_by=current_user.id,
    )
    db.add(event)

    # Update vehicle odometer
    vehicle.odometer_miles = data.miles
    db.add(vehicle)

    await db.commit()
    await db.refresh(event)
    return event


@vehicle_router.get(
    "/{vehicle_id}/odometer-history",
    response_model=list[OdometerEventRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_odometer_events(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(OdometerEvent)
        .where(OdometerEvent.vehicle_id == vehicle.id)
        .order_by(OdometerEvent.reported_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


# ══════════════════════════════════════════════
# Maintenance Service Types
# ══════════════════════════════════════════════


async def _seed_service_types(db: AsyncSessionDep, client_id: int) -> None:
    """Seed default service types for a client if none exist."""
    stmt = (
        select(func.count())
        .select_from(MaintenanceServiceType)
        .where(MaintenanceServiceType.client_id == client_id)
    )
    result = await db.execute(stmt)
    if result.scalar_one() > 0:
        return

    for st_data in DEFAULT_SERVICE_TYPES:
        st = MaintenanceServiceType(
            client_id=client_id,
            name=st_data["name"],
            category=st_data["category"],
            default_interval_miles=st_data["default_interval_miles"],
        )
        db.add(st)
    await db.commit()


@client_router.get(
    "/maintenance/service-types",
    response_model=list[ServiceTypeRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_service_types(
    client: ClientDep,
    db: AsyncSessionDep,
):
    await _seed_service_types(db, client.id)
    stmt = (
        select(MaintenanceServiceType)
        .where(MaintenanceServiceType.client_id == client.id)
        .order_by(MaintenanceServiceType.name)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@client_router.post(
    "/maintenance/service-types",
    response_model=ServiceTypeRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_service_type(
    client: ClientDep,
    db: AsyncSessionDep,
    data: ServiceTypeCreate,
):
    st = MaintenanceServiceType(client_id=client.id, **data.model_dump())
    db.add(st)
    await db.commit()
    await db.refresh(st)
    return st


# ══════════════════════════════════════════════
# PM Schedules
# ══════════════════════════════════════════════


@vehicle_router.get(
    "/{vehicle_id}/pm-schedules",
    response_model=list[PMScheduleRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_pm_schedules(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(PMSchedule)
        .where(PMSchedule.vehicle_id == vehicle.id)
        .order_by(PMSchedule.created_at.desc())
    )
    result = await db.execute(stmt)
    schedules = result.scalars().all()

    # Enrich with computed status and service type name
    enriched = []
    for s in schedules:
        data = PMScheduleRead.model_validate(s)
        if s.service_type_id:
            st = await MaintenanceServiceType.find(db, s.service_type_id)
            if st:
                data.service_type_name = st.name
        if s.next_due_miles is not None and vehicle.odometer_miles is not None:
            data.remaining_miles = s.next_due_miles - vehicle.odometer_miles
        enriched.append(data)
    return enriched


@vehicle_router.post(
    "/{vehicle_id}/pm-schedules",
    response_model=PMScheduleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_pm_schedule(
    vehicle: VehicleDep,
    client: ClientDep,
    db: AsyncSessionDep,
    data: PMScheduleCreate,
):
    # Auto-compute next_due_miles if not set
    dump = data.model_dump()
    if dump.get("next_due_miles") is None and dump.get("interval_miles"):
        baseline = vehicle.odometer_miles or 0
        dump["next_due_miles"] = baseline + dump["interval_miles"]

    schedule = PMSchedule(
        vehicle_id=vehicle.id,
        client_id=client.id,
        **dump,
    )
    db.add(schedule)
    await db.commit()
    await db.refresh(schedule)
    return schedule


@vehicle_router.put(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    response_model=PMScheduleRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_pm_schedule(
    schedule: PMScheduleDep,
    db: AsyncSessionDep,
    data: PMScheduleUpdate,
):
    update_data = data.model_dump(exclude_unset=True)

    # Recompute next_due_miles if interval changed
    if (
        "interval_miles" in update_data
        and update_data["interval_miles"] != schedule.interval_miles
    ):
        baseline = schedule.last_service_miles or 0
        update_data["next_due_miles"] = baseline + update_data["interval_miles"]

    for key, value in update_data.items():
        setattr(schedule, key, value)
    db.add(schedule)
    await db.commit()
    await db.refresh(schedule)
    return schedule


@vehicle_router.delete(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    status_code=204,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def delete_pm_schedule(
    schedule: PMScheduleDep,
    db: AsyncSessionDep,
):
    await db.delete(schedule)
    await db.commit()


# ══════════════════════════════════════════════
# Maintenance Records
# ══════════════════════════════════════════════


@vehicle_router.get(
    "/{vehicle_id}/maintenance-records",
    response_model=list[MaintenanceRecordRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_maintenance_records(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(MaintenanceRecord)
        .where(MaintenanceRecord.vehicle_id == vehicle.id)
        .order_by(MaintenanceRecord.performed_at.desc())
    )
    result = await db.execute(stmt)
    records = result.scalars().all()

    enriched = []
    for r in records:
        data = MaintenanceRecordRead.model_validate(r)
        if r.service_type_id:
            st = await MaintenanceServiceType.find(db, r.service_type_id)
            if st:
                data.service_type_name = st.name
        enriched.append(data)
    return enriched


@vehicle_router.post(
    "/{vehicle_id}/maintenance-records",
    response_model=MaintenanceRecordRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_maintenance_record(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: MaintenanceRecordCreate,
):
    record = MaintenanceRecord(
        vehicle_id=vehicle.id,
        created_by=current_user.id,
        **data.model_dump(),
    )
    db.add(record)

    # If odometer provided and higher than current, update vehicle + create event
    if data.odometer_miles and (
        not vehicle.odometer_miles or data.odometer_miles > vehicle.odometer_miles
    ):
        event = OdometerEvent(
            vehicle_id=vehicle.id,
            miles=data.odometer_miles,
            source=OdometerSource.maintenance,
            reported_at=data.performed_at,
            created_by=current_user.id,
        )
        db.add(event)
        vehicle.odometer_miles = data.odometer_miles
        db.add(vehicle)

    # If service type matches a PM schedule, update last_service + next_due
    if data.service_type_id:
        stmt = select(PMSchedule).where(
            PMSchedule.vehicle_id == vehicle.id,
            PMSchedule.service_type_id == data.service_type_id,
        )
        result = await db.execute(stmt)
        pm = result.scalar_one_or_none()
        if pm:
            record_miles = data.odometer_miles or vehicle.odometer_miles or 0
            pm.last_service_miles = record_miles
            pm.next_due_miles = record_miles + (pm.interval_miles or 0)
            db.add(pm)

    await db.commit()
    await db.refresh(record)
    return record


# ══════════════════════════════════════════════
# Work Orders
# ══════════════════════════════════════════════


async def _generate_work_order_number(db: AsyncSessionDep, client_id: int) -> str:
    """Generate a sequential work order number like WO-000123."""
    stmt = select(func.max(WorkOrder.work_order_number)).where(
        WorkOrder.client_id == client_id
    )
    result = await db.execute(stmt)
    last = result.scalar_one_or_none()
    if last:
        seq = int(last.split("-")[1]) + 1
    else:
        seq = 1
    return f"WO-{seq:06d}"


def _enrich_work_order(wo: WorkOrder, vehicle_unit: str | None = None) -> WorkOrderRead:
    """Enrich work order with computed fields."""
    data = WorkOrderRead.model_validate(wo)
    now = datetime.now(UTC)
    if wo.opened_at:
        opened = (
            wo.opened_at if wo.opened_at.tzinfo else wo.opened_at.replace(tzinfo=UTC)
        )
        data.days_open = floor((now - opened).total_seconds() / 86400)
        data.is_overdue = (
            wo.status in (WorkOrderStatus.open, WorkOrderStatus.in_progress)
            and (data.days_open or 0) > 7
        )
    data.vehicle_unit_number = vehicle_unit
    return data


@client_router.get(
    "/work-orders",
    response_model=FleetPage[WorkOrderRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_work_orders(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    status: WorkOrderStatus | None = None,
    priority: WorkOrderPriority | None = None,
    vehicle_id: int | None = None,
    search: str | None = None,
):
    stmt = select(WorkOrder).where(WorkOrder.client_id == client.id)
    if status is not None:
        stmt = stmt.where(WorkOrder.status == status)
    if priority is not None:
        stmt = stmt.where(WorkOrder.priority == priority)
    if vehicle_id is not None:
        stmt = stmt.where(WorkOrder.vehicle_id == vehicle_id)
    if search:
        stmt = stmt.where(
            WorkOrder.title.ilike(f"%{search}%")
            | WorkOrder.work_order_number.ilike(f"%{search}%")
        )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": WorkOrder.created_at,
            "status": WorkOrder.status,
            "priority": WorkOrder.priority,
        },
        default_column=WorkOrder.created_at,
    )

    async def transform(items: list) -> list:
        enriched = []
        for wo in items:
            v = await Vehicle.find(db, wo.vehicle_id)
            enriched.append(_enrich_work_order(wo, v.unit_number if v else None))
        return enriched

    return await paginate(db, stmt, transformer=transform)


@vehicle_router.get(
    "/{vehicle_id}/work-orders",
    response_model=list[WorkOrderRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_vehicle_work_orders(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    status: WorkOrderStatus | None = None,
):
    stmt = select(WorkOrder).where(WorkOrder.vehicle_id == vehicle.id)
    if status is not None:
        stmt = stmt.where(WorkOrder.status == status)
    stmt = stmt.order_by(WorkOrder.created_at.desc())
    result = await db.execute(stmt)
    return [
        _enrich_work_order(wo, vehicle.unit_number) for wo in result.scalars().all()
    ]


@vehicle_router.post(
    "/{vehicle_id}/work-orders",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_work_order(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: WorkOrderCreate,
):
    wo_number = await _generate_work_order_number(db, client.id)
    wo = WorkOrder(
        vehicle_id=vehicle.id,
        client_id=client.id,
        work_order_number=wo_number,
        created_by=current_user.id,
        **data.model_dump(),
    )
    db.add(wo)
    await db.flush()

    # Create initial status event
    event = WorkOrderStatusEvent(
        work_order_id=wo.id,
        from_status=None,
        to_status=wo.status.value,
        note="Work order created",
        changed_by=current_user.id,
    )
    db.add(event)
    await db.commit()
    await db.refresh(wo)
    return _enrich_work_order(wo, vehicle.unit_number)


@client_router.get(
    "/work-orders/{work_order_id}",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def get_work_order_detail(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    v = await Vehicle.find(db, wo.vehicle_id)
    return _enrich_work_order(wo, v.unit_number if v else None)


@client_router.put(
    "/work-orders/{work_order_id}",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_work_order(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
    data: WorkOrderUpdate,
):
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(wo, key, value)
    db.add(wo)
    await db.commit()
    await db.refresh(wo)
    v = await Vehicle.find(db, wo.vehicle_id)
    return _enrich_work_order(wo, v.unit_number if v else None)


@client_router.post(
    "/work-orders/{work_order_id}/status",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def change_work_order_status(
    wo: WorkOrderDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: WorkOrderStatusChange,
):
    allowed = _WO_VALID_TRANSITIONS.get(wo.status.value, [])
    if data.to_status.value not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status transition from {wo.status.value} to {data.to_status.value}",
        )

    event = WorkOrderStatusEvent(
        work_order_id=wo.id,
        from_status=wo.status.value,
        to_status=data.to_status.value,
        note=data.note,
        changed_by=current_user.id,
    )
    db.add(event)

    wo.status = data.to_status
    if data.to_status == WorkOrderStatus.completed:
        wo.completed_at = datetime.now(UTC)
    db.add(wo)
    await db.commit()
    await db.refresh(wo)
    v = await Vehicle.find(db, wo.vehicle_id)
    return _enrich_work_order(wo, v.unit_number if v else None)


@client_router.post(
    "/work-orders/{work_order_id}/complete",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def complete_work_order(
    wo: WorkOrderDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: WorkOrderCompleteRequest,
):
    if wo.status in (WorkOrderStatus.completed, WorkOrderStatus.cancelled):
        raise HTTPException(
            status_code=400,
            detail="Work order is already completed or cancelled",
        )

    event = WorkOrderStatusEvent(
        work_order_id=wo.id,
        from_status=wo.status.value,
        to_status=WorkOrderStatus.completed.value,
        note=data.resolution_notes or "Work order completed",
        changed_by=current_user.id,
    )
    db.add(event)

    wo.status = WorkOrderStatus.completed
    wo.completed_at = datetime.now(UTC)
    wo.resolution_notes = data.resolution_notes
    if data.actual_cost is not None:
        wo.actual_cost = data.actual_cost
    db.add(wo)
    await db.commit()
    await db.refresh(wo)
    v = await Vehicle.find(db, wo.vehicle_id)
    return _enrich_work_order(wo, v.unit_number if v else None)


@client_router.get(
    "/work-orders/{work_order_id}/status-events",
    response_model=list[WorkOrderStatusEventRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_work_order_status_events(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(WorkOrderStatusEvent)
        .where(WorkOrderStatusEvent.work_order_id == wo.id)
        .order_by(WorkOrderStatusEvent.changed_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@client_router.delete(
    "/work-orders/{work_order_id}",
    status_code=204,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def delete_work_order(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    await db.delete(wo)
    await db.commit()


# ══════════════════════════════════════════════
# Maintenance Alerts
# ══════════════════════════════════════════════


@client_router.get(
    "/maintenance-alerts",
    response_model=list[MaintenanceAlertRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_maintenance_alerts(
    client: ClientDep,
    db: AsyncSessionDep,
    unread_only: bool = False,
    type: MaintenanceAlertType | None = None,
    severity: MaintenanceAlertSeverity | None = None,
):
    stmt = select(MaintenanceAlert).where(MaintenanceAlert.client_id == client.id)
    if unread_only:
        stmt = stmt.where(MaintenanceAlert.is_read.is_(False))
    if type is not None:
        stmt = stmt.where(MaintenanceAlert.type == type)
    if severity is not None:
        stmt = stmt.where(MaintenanceAlert.severity == severity)
    stmt = stmt.order_by(MaintenanceAlert.created_at.desc())
    result = await db.execute(stmt)
    return result.scalars().all()


@client_router.patch(
    "/maintenance-alerts/{alert_id}",
    response_model=MaintenanceAlertRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_maintenance_alert(
    client: ClientDep,
    db: AsyncSessionDep,
    alert_id: int,
    data: MaintenanceAlertUpdate,
):
    alert = await MaintenanceAlert.find(db, alert_id)
    if alert is None or alert.client_id != client.id:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.is_read = data.is_read
    db.add(alert)
    await db.commit()
    await db.refresh(alert)
    return alert


@client_router.post(
    "/maintenance-alerts/recompute",
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def recompute_maintenance_alerts(
    client: ClientDep,
    db: AsyncSessionDep,
):
    """Recompute PM and work order alerts for the client."""

    # --- PM schedule alerts ---
    stmt = select(PMSchedule).where(PMSchedule.client_id == client.id)
    result = await db.execute(stmt)
    pm_schedules = result.scalars().all()

    for pm in pm_schedules:
        vehicle = await Vehicle.find(db, pm.vehicle_id)
        if not vehicle:
            continue
        current_miles = vehicle.odometer_miles or 0
        remaining = (pm.next_due_miles or 0) - current_miles

        due_soon_key = f"PM_DUE_SOON:{pm.id}"
        overdue_key = f"PM_OVERDUE:{pm.id}"

        if remaining > pm.due_soon_threshold_miles:
            # OK — remove any existing alerts
            await _delete_alert_by_key(db, client.id, due_soon_key)
            await _delete_alert_by_key(db, client.id, overdue_key)
        elif remaining > 0:
            # DUE_SOON
            await _delete_alert_by_key(db, client.id, overdue_key)
            await _upsert_alert(
                db,
                client.id,
                due_soon_key,
                MaintenanceAlertType.pm_due_soon,
                MaintenanceAlertSeverity.warning,
                f"PM Due Soon: {pm.service_name} for Unit {vehicle.unit_number}",
                f"{remaining} miles remaining until next service",
                vehicle_id=vehicle.id,
                pm_schedule_id=pm.id,
            )
        else:
            # OVERDUE
            await _delete_alert_by_key(db, client.id, due_soon_key)
            await _upsert_alert(
                db,
                client.id,
                overdue_key,
                MaintenanceAlertType.pm_overdue,
                MaintenanceAlertSeverity.critical,
                f"PM Overdue: {pm.service_name} for Unit {vehicle.unit_number}",
                f"{abs(remaining)} miles overdue",
                vehicle_id=vehicle.id,
                pm_schedule_id=pm.id,
            )

    # --- Work order alerts ---
    stmt = select(WorkOrder).where(
        WorkOrder.client_id == client.id,
        WorkOrder.status.in_([WorkOrderStatus.open, WorkOrderStatus.in_progress]),
    )
    result = await db.execute(stmt)
    open_wos = result.scalars().all()
    now = datetime.now(UTC)

    for wo in open_wos:
        vehicle = await Vehicle.find(db, wo.vehicle_id)
        unit = vehicle.unit_number if vehicle else "Unknown"
        days_open = floor((now - wo.opened_at).total_seconds() / 86400)

        urgent_key = f"WORK_ORDER_URGENT:{wo.id}"
        overdue_key = f"WORK_ORDER_OVERDUE:{wo.id}"

        if wo.priority == WorkOrderPriority.critical:
            await _upsert_alert(
                db,
                client.id,
                urgent_key,
                MaintenanceAlertType.work_order_urgent,
                MaintenanceAlertSeverity.critical,
                f"Urgent Work Order: {wo.title}",
                f"Unit {unit} - {days_open} days open",
                vehicle_id=wo.vehicle_id,
                work_order_id=wo.id,
            )

        if days_open > 7:
            await _upsert_alert(
                db,
                client.id,
                overdue_key,
                MaintenanceAlertType.work_order_overdue,
                MaintenanceAlertSeverity.warning,
                f"Overdue Work Order: {wo.title}",
                f"Unit {unit} - {days_open} days open",
                vehicle_id=wo.vehicle_id,
                work_order_id=wo.id,
            )

    await db.commit()
    return {"success": True, "message": "Alerts recomputed"}


async def _delete_alert_by_key(
    db: AsyncSessionDep, client_id: int, dedupe_key: str
) -> None:
    stmt = select(MaintenanceAlert).where(
        MaintenanceAlert.client_id == client_id,
        MaintenanceAlert.dedupe_key == dedupe_key,
    )
    result = await db.execute(stmt)
    alert = result.scalar_one_or_none()
    if alert:
        await db.delete(alert)


async def _upsert_alert(
    db: AsyncSessionDep,
    client_id: int,
    dedupe_key: str,
    alert_type: MaintenanceAlertType,
    severity: MaintenanceAlertSeverity,
    title: str,
    message: str,
    vehicle_id: int | None = None,
    work_order_id: int | None = None,
    pm_schedule_id: int | None = None,
) -> None:
    stmt = select(MaintenanceAlert).where(
        MaintenanceAlert.client_id == client_id,
        MaintenanceAlert.dedupe_key == dedupe_key,
    )
    result = await db.execute(stmt)
    existing = result.scalar_one_or_none()
    if existing:
        return  # Already exists, skip

    alert = MaintenanceAlert(
        client_id=client_id,
        type=alert_type,
        severity=severity,
        vehicle_id=vehicle_id,
        work_order_id=work_order_id,
        pm_schedule_id=pm_schedule_id,
        title=title,
        message=message,
        dedupe_key=dedupe_key,
    )
    db.add(alert)


# ══════════════════════════════════════════════
# DVIR Reports, Items & Defects
# ══════════════════════════════════════════════


@client_router.get(
    "/dvir/templates",
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def get_dvir_template():
    return {"items": DEFAULT_DVIR_CHECKLIST}


@client_router.get(
    "/dvir",
    response_model=FleetPage[DVIRReportRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_dvir_reports(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    vehicle_id: int | None = None,
    status: DVIRStatus | None = None,
):
    stmt = select(DVIRReport).where(DVIRReport.client_id == client.id)
    if vehicle_id is not None:
        stmt = stmt.where(DVIRReport.vehicle_id == vehicle_id)
    if status is not None:
        stmt = stmt.where(DVIRReport.status == status)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": DVIRReport.created_at,
            "inspection_type": DVIRReport.inspection_type,
        },
        default_column=DVIRReport.created_at,
    )

    async def transform(items: list) -> list:
        enriched = []
        for r in items:
            data = DVIRReportRead.model_validate(r)
            v = await Vehicle.find(db, r.vehicle_id)
            data.vehicle_unit_number = v.unit_number if v else None
            # Count defects
            cnt_stmt = (
                select(func.count())
                .select_from(DVIRDefect)
                .where(DVIRDefect.dvir_id == r.id)
            )
            cnt_result = await db.execute(cnt_stmt)
            data.defect_count = cnt_result.scalar_one()
            enriched.append(data)
        return enriched

    return await paginate(db, stmt, transformer=transform)


@vehicle_router.get(
    "/{vehicle_id}/dvir",
    response_model=list[DVIRReportRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_vehicle_dvir_reports(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(DVIRReport)
        .where(DVIRReport.vehicle_id == vehicle.id)
        .order_by(DVIRReport.created_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@vehicle_router.post(
    "/{vehicle_id}/dvir",
    response_model=DVIRReportRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_dvir_report(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: DVIRReportCreate,
):
    # Determine overall condition from items
    has_defects = False
    if data.items:
        has_defects = any(item.status.value == "defect" for item in data.items)

    overall_condition = (
        DVIROverallCondition.defects_found if has_defects else DVIROverallCondition.ok
    )
    dvir_status = DVIRStatus.defects_noted if has_defects else DVIRStatus.satisfactory

    dvir = DVIRReport(
        vehicle_id=vehicle.id,
        client_id=client.id,
        driver_id=data.driver_id,
        inspection_type=data.inspection_type,
        overall_condition=overall_condition,
        status=dvir_status,
        odometer=data.odometer,
        location=data.location,
        notes=data.notes,
        driver_signature=data.driver_signature,
    )
    db.add(dvir)
    await db.flush()

    # Create DVIR items and defects
    created_defects: list[DVIRDefect] = []
    created_work_orders: list[WorkOrder] = []

    if data.items:
        for item_data in data.items:
            dvir_item = DVIRItem(
                dvir_id=dvir.id,
                item_key=item_data.item_key,
                item_label=item_data.item_label,
                status=item_data.status,
                comment=item_data.comment,
            )
            db.add(dvir_item)

            # Create defect + auto work order for defect items
            if item_data.status.value == "defect":
                category = _DVIR_CATEGORY_MAP.get(item_data.item_key, "other")
                severity = "major"  # default
                requires_repair = True

                defect = DVIRDefect(
                    client_id=client.id,
                    dvir_id=dvir.id,
                    vehicle_id=vehicle.id,
                    category=category,
                    severity=severity,
                    description=item_data.comment
                    or f"{item_data.item_label} defect reported",
                    requires_repair=requires_repair,
                    status=DVIRDefectStatus.open,
                    created_by=current_user.id,
                )
                db.add(defect)
                await db.flush()
                created_defects.append(defect)

                # Auto-create work order
                if requires_repair:
                    wo_priority = _SEVERITY_TO_PRIORITY.get(severity, "medium")
                    wo_number = await _generate_work_order_number(db, client.id)
                    wo = WorkOrder(
                        vehicle_id=vehicle.id,
                        client_id=client.id,
                        work_order_number=wo_number,
                        title=f"DVIR Defect: {category.upper()} - {item_data.item_label}",
                        description=f"Defect reported during {data.inspection_type.value} inspection.\n\nDescription: {item_data.comment or item_data.item_label}",
                        priority=wo_priority,
                        source=WorkOrderSource.dvir_defect,
                        source_ref_id=str(defect.id),
                        created_by=current_user.id,
                    )
                    db.add(wo)
                    await db.flush()

                    wo_event = WorkOrderStatusEvent(
                        work_order_id=wo.id,
                        from_status=None,
                        to_status="open",
                        note="Auto-created from DVIR defect",
                        changed_by=current_user.id,
                    )
                    db.add(wo_event)

                    defect.work_order_id = wo.id
                    defect.status = DVIRDefectStatus.work_order_created
                    db.add(defect)

                    created_work_orders.append(wo)

    # Update vehicle odometer if higher
    if data.odometer and (
        not vehicle.odometer_miles or data.odometer > vehicle.odometer_miles
    ):
        event = OdometerEvent(
            vehicle_id=vehicle.id,
            miles=data.odometer,
            source=OdometerSource.manual,
            reported_at=datetime.now(UTC),
            created_by=current_user.id,
        )
        db.add(event)
        vehicle.odometer_miles = data.odometer
        db.add(vehicle)

    await db.commit()
    await db.refresh(dvir)

    resp = DVIRReportRead.model_validate(dvir)
    resp.vehicle_unit_number = vehicle.unit_number
    resp.defect_count = len(created_defects)
    return resp


@client_router.get(
    "/dvir/{dvir_id}",
    response_model=DVIRReportRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def get_dvir_detail(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
):
    v = await Vehicle.find(db, dvir.vehicle_id)
    resp = DVIRReportRead.model_validate(dvir)
    resp.vehicle_unit_number = v.unit_number if v else None

    cnt_stmt = (
        select(func.count())
        .select_from(DVIRDefect)
        .where(DVIRDefect.dvir_id == dvir.id)
    )
    cnt_result = await db.execute(cnt_stmt)
    resp.defect_count = cnt_result.scalar_one()
    return resp


@client_router.put(
    "/dvir/{dvir_id}",
    response_model=DVIRReportRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_dvir_report(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
    data: DVIRReportUpdate,
):
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(dvir, key, value)
    db.add(dvir)
    await db.commit()
    await db.refresh(dvir)
    return dvir


@client_router.get(
    "/dvir/{dvir_id}/items",
    response_model=list[DVIRItemRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_dvir_items(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(DVIRItem)
        .where(DVIRItem.dvir_id == dvir.id)
        .order_by(DVIRItem.created_at)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@client_router.get(
    "/dvir/{dvir_id}/defects",
    response_model=list[DVIRDefectRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_dvir_defects_by_inspection(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
):
    stmt = (
        select(DVIRDefect)
        .where(DVIRDefect.dvir_id == dvir.id)
        .order_by(DVIRDefect.created_at)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


@client_router.get(
    "/dvir-defects",
    response_model=list[DVIRDefectRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_dvir_defects(
    client: ClientDep,
    db: AsyncSessionDep,
    status: DVIRDefectStatus | None = None,
    vehicle_id: int | None = None,
):
    stmt = select(DVIRDefect).where(DVIRDefect.client_id == client.id)
    if status is not None:
        stmt = stmt.where(DVIRDefect.status == status)
    if vehicle_id is not None:
        stmt = stmt.where(DVIRDefect.vehicle_id == vehicle_id)
    stmt = stmt.order_by(DVIRDefect.created_at.desc())
    result = await db.execute(stmt)
    defects = result.scalars().all()

    enriched = []
    for d in defects:
        data = DVIRDefectRead.model_validate(d)
        v = await Vehicle.find(db, d.vehicle_id)
        data.vehicle_unit_number = v.unit_number if v else None
        enriched.append(data)
    return enriched


@client_router.patch(
    "/dvir-defects/{defect_id}",
    response_model=DVIRDefectRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def update_dvir_defect(
    client: ClientDep,
    db: AsyncSessionDep,
    defect_id: int,
    data: DVIRDefectUpdate,
):
    defect = await DVIRDefect.find(db, defect_id)
    if defect is None or defect.client_id != client.id:
        raise HTTPException(status_code=404, detail="Defect not found")

    if data.status is not None:
        valid_transitions: dict[str, list[str]] = {
            "open": ["acknowledged"],
            "acknowledged": ["work_order_created", "resolved"],
            "work_order_created": ["resolved"],
            "resolved": [],
        }
        allowed = valid_transitions.get(defect.status.value, [])
        if data.status.value not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status transition from {defect.status.value} to {data.status.value}",
            )

    if data.requires_repair is not None and defect.work_order_id:
        raise HTTPException(
            status_code=400,
            detail="Cannot change requires_repair after work order is created",
        )

    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(defect, key, value)
    db.add(defect)
    await db.commit()
    await db.refresh(defect)
    return defect


@client_router.post(
    "/dvir-defects/{defect_id}/create-work-order",
    response_model=WorkOrderRead,
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_MANAGE))],
)
async def create_work_order_from_defect(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    defect_id: int,
):
    defect = await DVIRDefect.find(db, defect_id)
    if defect is None or defect.client_id != client.id:
        raise HTTPException(status_code=404, detail="Defect not found")

    if defect.work_order_id:
        raise HTTPException(
            status_code=400,
            detail="Work order already created for this defect",
        )

    vehicle = await Vehicle.find(db, defect.vehicle_id)
    unit = vehicle.unit_number if vehicle else "Unknown"

    wo_priority = _SEVERITY_TO_PRIORITY.get(defect.severity.value, "medium")
    wo_number = await _generate_work_order_number(db, client.id)

    wo = WorkOrder(
        vehicle_id=defect.vehicle_id,
        client_id=client.id,
        work_order_number=wo_number,
        title=f"DVIR Defect: {defect.category.value.upper()} - Unit {unit}",
        description=defect.description,
        priority=wo_priority,
        source=WorkOrderSource.dvir_defect,
        source_ref_id=str(defect.id),
        created_by=current_user.id,
    )
    db.add(wo)
    await db.flush()

    wo_event = WorkOrderStatusEvent(
        work_order_id=wo.id,
        from_status=None,
        to_status="open",
        note="Manually created from DVIR defect",
        changed_by=current_user.id,
    )
    db.add(wo_event)

    defect.work_order_id = wo.id
    defect.status = DVIRDefectStatus.work_order_created
    db.add(defect)

    await db.commit()
    await db.refresh(wo)
    return _enrich_work_order(wo, unit)


@vehicle_router.get(
    "/{vehicle_id}/dvir-defects",
    response_model=list[DVIRDefectRead],
    dependencies=[Depends(require_permission(PERMISSIONS.FLEET_VIEW))],
)
async def list_vehicle_dvir_defects(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
    limit: int = 5,
):
    stmt = (
        select(DVIRDefect)
        .where(DVIRDefect.vehicle_id == vehicle.id)
        .order_by(DVIRDefect.created_at.desc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


# ══════════════════════════════════════════════
# VIN Decode (open to any authenticated user)
# ══════════════════════════════════════════════

NHTSA_DECODE_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/decodevin/{vin}?format=json"


@vin_router.get(
    "/vin-decode/{vin}",
    response_model=VINDecodeResult,
)
async def decode_vin(
    vin: str,
    current_user: CurrentUser,
):
    vin = vin.strip().upper()
    if len(vin) != 17:
        raise HTTPException(status_code=400, detail="VIN must be exactly 17 characters")

    # Check cache
    now = datetime.now(UTC)
    if vin in _vin_cache:
        cached_result, cached_at = _vin_cache[vin]
        age = (now - cached_at).total_seconds()
        if age < _VIN_CACHE_TTL_SECONDS:
            return cached_result

    # Call NHTSA API
    url = NHTSA_DECODE_URL.format(vin=vin)
    try:
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            resp = await http_client.get(url)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        logger.exception("NHTSA VIN decode failed", vin=vin)
        raise HTTPException(
            status_code=502,
            detail="Failed to decode VIN from NHTSA",
        ) from exc

    # Parse NHTSA results — they return a flat list of {Variable, Value} pairs
    results_list = data.get("Results", [])
    values: dict[str, str | None] = {}
    for item in results_list:
        var_name = item.get("Variable", "")
        val = item.get("Value")
        if val and val.strip():
            values[var_name] = val.strip()

    decoded = VINDecodeResult(
        vin=vin,
        year=values.get("Model Year"),
        make=values.get("Make"),
        model=values.get("Model"),
        body_class=values.get("Body Class"),
        gvwr=values.get("Gross Vehicle Weight Rating From"),
        fuel_type=values.get("Fuel Type - Primary"),
    )

    # Cache result
    _vin_cache[vin] = (decoded, now)

    return decoded
