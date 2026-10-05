"""Fleet maintenance endpoints — thin wrappers delegating to fleet_service (P2.6)."""

import re
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fleet_maintenance import (
    DVIRDefect,
    DVIRDefectStatus,
    DVIRItem,
    DVIRReport,
    DVIRStatus,
    MaintenanceAlert,
    MaintenanceAlertSeverity,
    MaintenanceAlertType,
    MaintenanceServiceType,
    OdometerEvent,
    WorkOrder,
    WorkOrderPriority,
    WorkOrderStatus,
    WorkOrderStatusEvent,
)
from fleetmule_core.services import fleet_service
from sqlmodel import func, select

from src.api.agent_action import agent_action
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    DVIRReportDep,
    PMScheduleDep,
    VehicleDep,
    WorkOrderDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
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

# Routes nested under /carriers/{client_id}/vehicles
vehicle_router = APIRouter()

# Routes nested under /carriers/{client_id}
client_router = APIRouter()

# Top-level routes (no client nesting)
vin_router = APIRouter()

# In-memory VIN decode cache: {vin: (result, cached_at)}
_vin_cache: dict[str, tuple[VINDecodeResult, datetime]] = {}
_VIN_CACHE_TTL_SECONDS = 86400  # 24 hours
# Nothing else evicts: a hit reads, it never deletes.
_VIN_CACHE_MAX_ENTRIES = 5000

# The VIN is interpolated into the vPIC request path, so the character set is
# what matters here; the length bounds stay wide enough for a pre-1981 VIN.
_VIN_PATTERN = re.compile(r"^[A-Z0-9]{3,17}$")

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
    operation_id="record_odometer_event",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def record_odometer(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: OdometerEventCreate,
):
    try:
        event = await fleet_service.record_odometer_event(
            db,
            actor=current_user,
            vehicle=vehicle,
            miles=data.miles,
            source=data.source,
            source_ref_id=data.source_ref_id,
        )
        await db.commit()
        await db.refresh(event)
        return event
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "record_odometer_failed", vehicle_id=vehicle.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to record odometer event: {exc}",
        ) from exc


@vehicle_router.get(
    "/{vehicle_id}/odometer-history",
    response_model=list[OdometerEventRead],
    operation_id="list_odometer_events",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


# ══════════════════════════════════════════════
# Maintenance Service Types
# ══════════════════════════════════════════════


@client_router.get(
    "/maintenance/service-types",
    response_model=list[ServiceTypeRead],
    operation_id="list_service_types",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_service_types(
    client: ClientDep,
    db: AsyncSessionDep,
):
    await fleet_service.seed_service_types_for_client(db, client.id)
    stmt = (
        select(MaintenanceServiceType)
        .where(MaintenanceServiceType.client_id == client.id)
        .order_by(MaintenanceServiceType.name)
    )
    result = await db.exec(stmt)
    return result.all()


@client_router.post(
    "/maintenance/service-types",
    response_model=ServiceTypeRead,
    operation_id="create_service_type",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_service_type(
    client: ClientDep,
    db: AsyncSessionDep,
    data: ServiceTypeCreate,
):
    try:
        st = MaintenanceServiceType(client_id=client.id, **data.model_dump())
        db.add(st)
        await db.commit()
        await db.refresh(st)
        return st
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "create_service_type_failed", client_id=client.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create service type: {exc}",
        ) from exc


# ══════════════════════════════════════════════
# PM Schedules
# ══════════════════════════════════════════════


@vehicle_router.get(
    "/{vehicle_id}/pm-schedules",
    response_model=list[PMScheduleRead],
    operation_id="list_pm_schedules",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_pm_schedules(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    rows = await fleet_service.list_pm_schedules_for_vehicle(db, vehicle)
    return [PMScheduleRead.model_validate(r) for r in rows]


async def _require_carrier_row(
    db: AsyncSessionDep, model: Any, row_id: int | None, client_id: int, noun: str
) -> None:
    """404 unless ``row_id`` is empty or names this carrier's ``model`` row.

    Schedules and records store these ids as given, and their lists read the
    service type's name back by id alone.
    """
    if row_id is None:
        return
    found = await db.exec(
        select(model.id).where(model.id == row_id, model.client_id == client_id)
    )
    if found.first() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"{noun} not found"
        )


@vehicle_router.post(
    "/{vehicle_id}/pm-schedules",
    response_model=PMScheduleRead,
    operation_id="create_pm_schedule",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_pm_schedule(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: PMScheduleCreate,
):
    await _require_carrier_row(
        db, MaintenanceServiceType, data.service_type_id, client.id, "Service type"
    )
    try:
        schedule = await fleet_service.create_pm_schedule(
            db,
            actor=current_user,
            vehicle=vehicle,
            client_id=client.id,
            data=data.model_dump(),
        )
        await db.commit()
        await db.refresh(schedule)
        return schedule
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_pm_schedule_failed", vehicle_id=vehicle.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create PM schedule: {exc}",
        ) from exc


@vehicle_router.put(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    response_model=PMScheduleRead,
    operation_id="update_pm_schedule",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_pm_schedule(
    schedule: PMScheduleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: PMScheduleUpdate,
):
    try:
        updated = await fleet_service.update_pm_schedule(
            db,
            actor=current_user,
            schedule=schedule,
            data=data.model_dump(exclude_unset=True),
        )
        await db.commit()
        await db.refresh(updated)
        return updated
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_pm_schedule_failed", schedule_id=schedule.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update PM schedule: {exc}",
        ) from exc


@vehicle_router.delete(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    status_code=204,
    operation_id="delete_pm_schedule",
    openapi_extra=agent_action("delete_record"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def delete_pm_schedule(
    schedule: PMScheduleDep,
    db: AsyncSessionDep,
):
    try:
        await db.delete(schedule)
        await db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "delete_pm_schedule_failed", schedule_id=schedule.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete PM schedule: {exc}",
        ) from exc


# ══════════════════════════════════════════════
# Maintenance Records
# ══════════════════════════════════════════════


@vehicle_router.get(
    "/{vehicle_id}/maintenance-records",
    response_model=list[MaintenanceRecordRead],
    operation_id="list_maintenance_records",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_maintenance_records(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    rows = await fleet_service.list_maintenance_records_for_vehicle(db, vehicle)
    return [MaintenanceRecordRead.model_validate(r) for r in rows]


@vehicle_router.post(
    "/{vehicle_id}/maintenance-records",
    response_model=MaintenanceRecordRead,
    operation_id="create_maintenance_record",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_maintenance_record(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: MaintenanceRecordCreate,
):
    await _require_carrier_row(
        db,
        MaintenanceServiceType,
        data.service_type_id,
        vehicle.client_id,
        "Service type",
    )
    await _require_carrier_row(
        db, WorkOrder, data.work_order_id, vehicle.client_id, "Work order"
    )
    try:
        record = await fleet_service.create_maintenance_record(
            db,
            actor=current_user,
            vehicle=vehicle,
            data=data.model_dump(),
        )
        await db.commit()
        await db.refresh(record)
        return record
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_maintenance_record_failed", vehicle_id=vehicle.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create maintenance record: {exc}",
        ) from exc


# ══════════════════════════════════════════════
# Work Orders
# ══════════════════════════════════════════════


@client_router.get(
    "/work-orders",
    response_model=FleetPage[WorkOrderRead],
    operation_id="list_work_orders",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_work_orders(
    client: ClientDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
    status: WorkOrderStatus | None = None,
    priority: WorkOrderPriority | None = None,
    vehicle_id: int | None = None,
    search: str | None = Query(None, max_length=200),
):
    stmt = select(WorkOrder).where(WorkOrder.client_id == client.id)
    if status is not None:
        stmt = stmt.where(WorkOrder.status == status)
    if priority is not None:
        stmt = stmt.where(WorkOrder.priority == priority)
    if vehicle_id is not None:
        stmt = stmt.where(WorkOrder.vehicle_id == vehicle_id)
    if search:
        escaped = escape_ilike(search)
        stmt = stmt.where(
            WorkOrder.title.ilike(f"%{escaped}%")
            | WorkOrder.work_order_number.ilike(f"%{escaped}%")
        )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "id": WorkOrder.id,
            "created_at": WorkOrder.created_at,
            "title": WorkOrder.title,
            "status": WorkOrder.status,
            "priority": WorkOrder.priority,
            "assigned_to": WorkOrder.assigned_to,
            "estimated_cost": WorkOrder.estimated_cost,
        },
        default_column=WorkOrder.created_at,
    )

    async def transform(items: list) -> list:
        # Batch vehicle lookup — one query instead of one per work order (PGFU-002)
        # Scope by client.id to prevent cross-tenant unit_number leakage.
        vehicle_ids = list({wo.vehicle_id for wo in items if wo.vehicle_id is not None})
        unit_map: dict[int, str | None] = {}
        if vehicle_ids:
            v_stmt = select(Vehicle.id, Vehicle.unit_number).where(
                Vehicle.id.in_(vehicle_ids),
                Vehicle.client_id == client.id,
            )
            v_result = await db.exec(v_stmt)
            unit_map = {row[0]: row[1] for row in v_result.all()}

        return [
            WorkOrderRead.model_validate(
                fleet_service.enrich_work_order(wo, unit_map.get(wo.vehicle_id))
            )
            for wo in items
        ]

    return await paginate(db, stmt, transformer=transform)


@vehicle_router.get(
    "/{vehicle_id}/work-orders",
    response_model=list[WorkOrderRead],
    operation_id="list_vehicle_work_orders",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return [
        WorkOrderRead.model_validate(
            fleet_service.enrich_work_order(wo, vehicle.unit_number)
        )
        for wo in result.all()
    ]


@vehicle_router.post(
    "/{vehicle_id}/work-orders",
    response_model=WorkOrderRead,
    operation_id="create_work_order",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_work_order(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: WorkOrderCreate,
):
    try:
        wo_data = await fleet_service.create_work_order(
            db,
            actor=current_user,
            vehicle=vehicle,
            client_id=client.id,
            data=data.model_dump(),
        )

        # --- Notification: Work Order Created (best-effort, swallowed) ---
        try:
            from fleetmule_core.services.notification_service import (
                notify_work_order_created,
            )

            await notify_work_order_created(
                client_id=client.id,
                work_order_id=wo_data["id"],
                vehicle_unit=vehicle.unit_number or f"Vehicle #{vehicle.id}",
                description=wo_data.get("description")
                or wo_data.get("title")
                or "Maintenance",
                db=db,
            )
        except Exception:
            logger.exception(
                "work_order_notification_failed", work_order_id=wo_data.get("id")
            )

        await db.commit()
        return WorkOrderRead.model_validate(wo_data)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_work_order_failed", vehicle_id=vehicle.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create work order: {exc}",
        ) from exc


@client_router.get(
    "/work-orders/{work_order_id}",
    response_model=WorkOrderRead,
    operation_id="get_work_order",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def get_work_order_detail(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    v = await Vehicle.find(db, wo.vehicle_id)
    return WorkOrderRead.model_validate(
        fleet_service.enrich_work_order(wo, v.unit_number if v else None)
    )


@client_router.put(
    "/work-orders/{work_order_id}",
    response_model=WorkOrderRead,
    operation_id="update_work_order",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_work_order(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
    data: WorkOrderUpdate,
):
    try:
        update_data = data.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(wo, key, value)
        db.add(wo)
        await db.commit()
        await db.refresh(wo)
        v = await Vehicle.find(db, wo.vehicle_id)
        return WorkOrderRead.model_validate(
            fleet_service.enrich_work_order(wo, v.unit_number if v else None)
        )
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "update_work_order_failed", work_order_id=wo.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update work order: {exc}",
        ) from exc


@client_router.post(
    "/work-orders/{work_order_id}/status",
    response_model=WorkOrderRead,
    operation_id="change_work_order_status",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def change_work_order_status(
    wo: WorkOrderDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: WorkOrderStatusChange,
):
    try:
        wo_data = await fleet_service.change_work_order_status(
            db,
            actor=current_user,
            wo=wo,
            to_status=data.to_status,
            note=data.note,
        )
        await db.commit()
        return WorkOrderRead.model_validate(wo_data)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "change_work_order_status_failed", work_order_id=wo.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to change work order status: {exc}",
        ) from exc


@client_router.post(
    "/work-orders/{work_order_id}/complete",
    response_model=WorkOrderRead,
    operation_id="complete_work_order",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def complete_work_order(
    wo: WorkOrderDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    # Defaulted because every field is optional, so a bare call is a valid
    # one; required, a bare call was a 422 naming only the body.
    data: WorkOrderCompleteRequest = WorkOrderCompleteRequest(),
):
    try:
        wo_data = await fleet_service.complete_work_order(
            db,
            actor=current_user,
            wo=wo,
            resolution_notes=data.resolution_notes,
            actual_cost=data.actual_cost,
        )
        await db.commit()
        return WorkOrderRead.model_validate(wo_data)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "complete_work_order_failed", work_order_id=wo.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to complete work order: {exc}",
        ) from exc


@client_router.get(
    "/work-orders/{work_order_id}/status-events",
    response_model=list[WorkOrderStatusEventRead],
    operation_id="list_work_order_status_events",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


@client_router.delete(
    "/work-orders/{work_order_id}",
    status_code=204,
    operation_id="delete_work_order",
    openapi_extra=agent_action("delete_record"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def delete_work_order(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    try:
        await db.delete(wo)
        await db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "delete_work_order_failed", work_order_id=wo.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete work order: {exc}",
        ) from exc


# ══════════════════════════════════════════════
# Maintenance Alerts
# ══════════════════════════════════════════════


@client_router.get(
    "/maintenance-alerts",
    response_model=list[MaintenanceAlertRead],
    operation_id="list_maintenance_alerts",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


@client_router.patch(
    "/maintenance-alerts/{alert_id}",
    response_model=MaintenanceAlertRead,
    operation_id="update_maintenance_alert",
    openapi_extra=agent_action("acknowledge_alert"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_maintenance_alert(
    client: ClientDep,
    db: AsyncSessionDep,
    alert_id: int,
    data: MaintenanceAlertUpdate,
):
    try:
        alert = await MaintenanceAlert.find(db, alert_id)
        if alert is None or alert.client_id != client.id:
            raise HTTPException(status_code=404, detail="Alert not found")
        alert.is_read = data.is_read
        db.add(alert)
        await db.commit()
        await db.refresh(alert)
        return alert
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "update_maintenance_alert_failed", alert_id=alert_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update maintenance alert: {exc}",
        ) from exc


@client_router.post(
    "/maintenance-alerts/recompute",
    operation_id="recompute_maintenance_alerts",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def recompute_maintenance_alerts(
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
):
    try:
        result = await fleet_service.recompute_maintenance_alerts(
            db,
            actor=current_user,
            client_id=client.id,
        )
        await db.commit()
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "recompute_maintenance_alerts_failed", client_id=client.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to recompute maintenance alerts: {exc}",
        ) from exc


# ══════════════════════════════════════════════
# DVIR Reports, Items & Defects
# ══════════════════════════════════════════════


@client_router.get(
    "/dvir/templates",
    operation_id="get_dvir_template",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def get_dvir_template():
    return {"items": DEFAULT_DVIR_CHECKLIST}


@client_router.get(
    "/dvir",
    response_model=FleetPage[DVIRReportRead],
    operation_id="list_dvir_reports",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
        # Batch vehicle lookup — one query instead of one per report (PGFU-003)
        # Scope by client.id to prevent cross-tenant unit_number leakage.
        vehicle_ids = list({r.vehicle_id for r in items if r.vehicle_id is not None})
        unit_map: dict[int, str | None] = {}
        if vehicle_ids:
            v_stmt = select(Vehicle.id, Vehicle.unit_number).where(
                Vehicle.id.in_(vehicle_ids),
                Vehicle.client_id == client.id,
            )
            v_result = await db.exec(v_stmt)
            unit_map = {row[0]: row[1] for row in v_result.all()}

        # Batch driver lookup — one query instead of one per report.
        # Scope by client.id to prevent cross-tenant driver_name leakage.
        driver_ids = list({r.driver_id for r in items if r.driver_id is not None})
        driver_name_map: dict[int, str] = {}
        if driver_ids:
            d_stmt = select(Driver.id, Driver.first_name, Driver.last_name).where(
                Driver.id.in_(driver_ids),
                Driver.client_id == client.id,
            )
            d_result = await db.exec(d_stmt)
            driver_name_map = {
                row[0]: f"{row[1]} {row[2]}".strip() for row in d_result.all()
            }

        # Batch defect counts — one GROUP BY query instead of one COUNT per report (PGFU-003)
        report_ids = [r.id for r in items if r.id is not None]
        defect_map: dict[int, int] = {}
        if report_ids:
            cnt_stmt = (
                select(DVIRDefect.dvir_id, func.count())
                .where(DVIRDefect.dvir_id.in_(report_ids))
                .group_by(DVIRDefect.dvir_id)
            )
            cnt_result = await db.exec(cnt_stmt)
            defect_map = {row[0]: row[1] for row in cnt_result.all()}

        enriched = []
        for r in items:
            data = DVIRReportRead.model_validate(r)
            data.vehicle_unit_number = unit_map.get(r.vehicle_id)
            data.driver_name = driver_name_map.get(r.driver_id) if r.driver_id else None
            data.defect_count = defect_map.get(r.id, 0)
            enriched.append(data)
        return enriched

    return await paginate(db, stmt, transformer=transform)


@vehicle_router.get(
    "/{vehicle_id}/dvir",
    response_model=list[DVIRReportRead],
    operation_id="list_vehicle_dvir_reports",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


@vehicle_router.post(
    "/{vehicle_id}/dvir",
    response_model=DVIRReportRead,
    operation_id="create_dvir_report",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_dvir_report(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: DVIRReportCreate,
):
    try:
        result_data = await fleet_service.create_dvir_report(
            db,
            actor=current_user,
            vehicle=vehicle,
            client_id=client.id,
            inspection_type=data.inspection_type,
            driver_id=data.driver_id,
            odometer=data.odometer,
            location=data.location,
            notes=data.notes,
            driver_signature=data.driver_signature,
            items=data.items,
        )
        await db.commit()
        return DVIRReportRead.model_validate(result_data)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_dvir_report_failed", vehicle_id=vehicle.id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create DVIR report: {exc}",
        ) from exc


@client_router.get(
    "/dvir/{dvir_id}",
    response_model=DVIRReportRead,
    operation_id="get_dvir_report",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def get_dvir_detail(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
):
    # Scope by dvir.client_id (== validated client.id) to prevent
    # cross-tenant vehicle and driver name leakage.
    v_stmt = select(Vehicle).where(
        Vehicle.id == dvir.vehicle_id,
        Vehicle.client_id == dvir.client_id,
    )
    v_result = await db.exec(v_stmt)
    v = v_result.first()
    resp = DVIRReportRead.model_validate(dvir)
    resp.vehicle_unit_number = v.unit_number if v else None
    if dvir.driver_id is not None:
        d_stmt = select(Driver).where(
            Driver.id == dvir.driver_id,
            Driver.client_id == dvir.client_id,
        )
        d_result = await db.exec(d_stmt)
        d = d_result.first()
        resp.driver_name = f"{d.first_name} {d.last_name}".strip() if d else None
    cnt_stmt = (
        select(func.count())
        .select_from(DVIRDefect)
        .where(DVIRDefect.dvir_id == dvir.id)
    )
    cnt_result = await db.exec(cnt_stmt)
    resp.defect_count = cnt_result.one()
    return resp


@client_router.put(
    "/dvir/{dvir_id}",
    response_model=DVIRReportRead,
    operation_id="update_dvir_report",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_dvir_report(
    dvir: DVIRReportDep,
    db: AsyncSessionDep,
    data: DVIRReportUpdate,
):
    try:
        update_data = data.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(dvir, key, value)
        db.add(dvir)
        await db.commit()
        await db.refresh(dvir)
        return dvir
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("update_dvir_report_failed", dvir_id=dvir.id, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update DVIR report: {exc}",
        ) from exc


@client_router.get(
    "/dvir/{dvir_id}/items",
    response_model=list[DVIRItemRead],
    operation_id="list_dvir_items",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


@client_router.get(
    "/dvir/{dvir_id}/defects",
    response_model=list[DVIRDefectRead],
    operation_id="list_dvir_defects_by_inspection",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


@client_router.get(
    "/dvir-defects",
    response_model=list[DVIRDefectRead],
    operation_id="list_dvir_defects",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    defects = result.all()

    # Batch vehicle lookup — one query instead of one per defect
    vehicle_ids = list({d.vehicle_id for d in defects if d.vehicle_id is not None})
    unit_map: dict[int, str | None] = {}
    if vehicle_ids:
        v_stmt = select(Vehicle.id, Vehicle.unit_number).where(
            Vehicle.id.in_(vehicle_ids)
        )
        v_result = await db.exec(v_stmt)
        unit_map = {row[0]: row[1] for row in v_result.all()}

    enriched = []
    for d in defects:
        data = DVIRDefectRead.model_validate(d)
        data.vehicle_unit_number = unit_map.get(d.vehicle_id)
        enriched.append(data)
    return enriched


@client_router.patch(
    "/dvir-defects/{defect_id}",
    response_model=DVIRDefectRead,
    operation_id="update_dvir_defect",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_dvir_defect(
    client: ClientDep,
    db: AsyncSessionDep,
    defect_id: int,
    data: DVIRDefectUpdate,
):
    try:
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
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "update_dvir_defect_failed", defect_id=defect_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update DVIR defect: {exc}",
        ) from exc


@client_router.post(
    "/dvir-defects/{defect_id}/create-work-order",
    response_model=WorkOrderRead,
    operation_id="create_work_order_from_defect",
    openapi_extra=agent_action("other"),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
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
    try:
        wo_data = await fleet_service.create_work_order_from_defect(
            db,
            actor=current_user,
            client_id=client.id,
            defect=defect,
        )

        # --- Notification: Work Order Created (best-effort, swallowed) ---
        try:
            from fleetmule_core.services.notification_service import (
                notify_work_order_created,
            )

            _vehicle = (
                await Vehicle.find(db, defect.vehicle_id) if defect.vehicle_id else None
            )
            await notify_work_order_created(
                client_id=client.id,
                work_order_id=wo_data["id"],
                vehicle_unit=(_vehicle.unit_number if _vehicle else None)
                or f"Vehicle #{defect.vehicle_id}",
                description=wo_data.get("description")
                or wo_data.get("title")
                or "Maintenance",
                db=db,
            )
        except Exception:
            logger.exception(
                "work_order_notification_failed", work_order_id=wo_data.get("id")
            )

        await db.commit()
        return WorkOrderRead.model_validate(wo_data)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "create_work_order_from_defect_failed", defect_id=defect_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create work order from defect: {exc}",
        ) from exc


@vehicle_router.get(
    "/{vehicle_id}/dvir-defects",
    response_model=list[DVIRDefectRead],
    operation_id="list_vehicle_dvir_defects",
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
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
    result = await db.exec(stmt)
    return result.all()


# ══════════════════════════════════════════════
# VIN Decode
# ══════════════════════════════════════════════


def _evict_expired_vins(now: datetime) -> None:
    """Drop expired entries, and clear outright if that leaves it still full.

    Clearing is safe: this is a latency cache over a public API, so a lost
    entry costs one refetch.
    """
    for key, (_, cached_at) in list(_vin_cache.items()):
        if (now - cached_at).total_seconds() >= _VIN_CACHE_TTL_SECONDS:
            _vin_cache.pop(key, None)
    if len(_vin_cache) >= _VIN_CACHE_MAX_ENTRIES:
        _vin_cache.clear()


# Served at two paths, both real, and neither may be removed.
#
# ``vin_router`` is mounted under prefix ``/vehicles`` and the route below
# repeats the segment, so the historical spelling is the doubled
# ``/api/v1/vehicles/vehicles/vin-decode``. The committed agent tool manifest
# carries that one and fleetmule-agents consumes the manifest by pin, so it
# keeps answering — and stays the only one in the OpenAPI schema, or the
# manifest would grow a second tool for a single call.
#
# ``/vin-decode`` is what anyone writing the URL by hand reaches for. It did
# not exist until ENG-643, by which time fleetmule-platform-web had already
# been moved onto it, so every VIN decode from the browser 404'd in between.
#
# When fleetmule-agents is next re-released off a regenerated manifest, the
# doubled path can become the alias and this one the documented route.
@vin_router.get(
    "/vehicles/vin-decode",
    response_model=VINDecodeResult,
    operation_id="vin_decode",
)
@vin_router.get(
    "/vin-decode",
    response_model=VINDecodeResult,
    operation_id="vin_decode_alias",
    include_in_schema=False,
)
async def vin_decode(
    current_user: CurrentUser,
    vin: str,
):
    """Decode a VIN using the NHTSA vPIC API. Results are cached for 24 h."""
    vin = "".join(vin.split()).upper()  # cards space VINs into groups
    if not _VIN_PATTERN.match(vin):
        raise HTTPException(
            status_code=400,
            detail="A VIN is up to 17 letters and digits, with no other characters",
        )

    # Check cache
    now = datetime.now(UTC)
    cached = _vin_cache.get(vin)
    if cached:
        result, cached_at = cached
        age = (now - cached_at).total_seconds()
        if age < _VIN_CACHE_TTL_SECONDS:
            return result

    url = f"https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{vin}?format=json"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPStatusError as exc:
        logger.warning("vin_decode_api_error", vin=vin, status=exc.response.status_code)
        raise HTTPException(
            status_code=502,
            detail="VIN decode service returned an error",
        ) from None
    except (httpx.RequestError, ValueError) as exc:
        # A connect timeout's str() is empty, so the type has to carry it.
        logger.warning(
            "vin_decode_request_failed",
            vin=vin,
            error_type=type(exc).__name__,
            error=str(exc) or None,
        )
        raise HTTPException(
            status_code=502,
            detail="VIN decode service is unavailable",
        ) from None

    rows = payload.get("Results") if isinstance(payload, dict) else None
    if not rows or not isinstance(rows[0], dict):
        logger.warning("vin_decode_unexpected_payload", vin=vin)
        raise HTTPException(
            status_code=502,
            detail="VIN decode service returned an unexpected response",
        )

    results = rows[0]
    # vPIC sends the year as text, and sends "Not Applicable" as readily as "".
    raw_year = (results.get("ModelYear") or "").strip()
    year = (int(raw_year) if raw_year.isdigit() else 0) or None
    make = results.get("Make") or None
    model = results.get("Model") or None

    # Codes arrive comma-separated ("1,4,14") and most of them accompany a full
    # decode — "1", a check digit that does not calculate, is what a VIN read off
    # a cab card trips routinely. An empty decode is the failure, not a code.
    if not (year or make or model):
        # The upstream text names the data source, and this route is an agent
        # tool whose errors reach customers through Molly. Log it, do not send it.
        logger.info(
            "vin_decode_no_match",
            vin=vin,
            error_code=results.get("ErrorCode") or None,
            error_text=results.get("ErrorText") or None,
        )
        raise HTTPException(
            status_code=400,
            detail="That VIN could not be decoded — check it against the vehicle",
        )

    result = VINDecodeResult(
        vin=vin,
        year=year,
        make=make,
        model=model,
        body_class=results.get("BodyClass") or None,
        gvwr=results.get("GVWR") or None,
        fuel_type=results.get("FuelTypePrimary") or None,
    )

    if len(_vin_cache) >= _VIN_CACHE_MAX_ENTRIES:
        _evict_expired_vins(now)
    _vin_cache[vin] = (result, now)
    return result
