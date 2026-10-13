"""Fleet maintenance endpoints — thin wrappers delegating to fleet_service (P2.6)."""

import re
from datetime import UTC, datetime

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

from src.api.agent_action import agent_action, agent_brief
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
#: Whether the pinned fleetmule-core keeps maintenance alerts in step with the
#: writes that move them (``fleet_service.sync_maintenance_alerts``, A7). At a
#: pin that predates it the two deletes below behave as they did — the alert of
#: a deleted schedule or work order is left for the next recompute — rather than
#: answering 500. Delete this, its two uses and ``requires_a7_core`` in
#: ``tests/conftest.py`` in the commit that moves the pin past that release.
MAINTENANCE_ALERT_SYNC_IN_CORE = hasattr(fleet_service, "sync_maintenance_alerts")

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
    openapi_extra=agent_action(
        "other",
        brief="Logs a new odometer reading for a unit and sets its current mileage; must be above the current one. To correct a wrong value use update_vehicle_odometer.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "miles": "New odometer reading in miles, whole number. Must be higher than the unit's current reading or the call is refused.",
            "source": "Where the reading came from: manual (default) or maintenance.",
            "source_ref_id": "Optional reference for the source, e.g. a work order number. Usually left out.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Odometer reading history for one unit, newest first (miles, source, when). Only the current mileage: get_vehicle.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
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
    openapi_extra=agent_brief(
        "Lists the carrier's maintenance service types (oil change, preventive, repair, other) with default mile intervals; seeds standard ones on first call."
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Adds a custom maintenance service type for the carrier. Sends nothing. Not a schedule (create_pm_schedule) or a logged service (create_maintenance_record).",
        params={
            "name": "Name of the service type, e.g. 'Brake inspection'.",
            "category": "oil_change, preventive, repair or other. Default other.",
            "default_interval_miles": "Usual miles between this service, whole number, e.g. 25000. Optional.",
            "is_active": "false hides the type from new use. Default true.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Preventive-maintenance schedules for one unit: interval, last service, next due, miles remaining. Carrier-wide due or overdue: list_maintenance_alerts.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def list_pm_schedules(
    vehicle: VehicleDep,
    db: AsyncSessionDep,
):
    rows = await fleet_service.list_pm_schedules_for_vehicle(db, vehicle)
    return [PMScheduleRead.model_validate(r) for r in rows]


@vehicle_router.post(
    "/{vehicle_id}/pm-schedules",
    response_model=PMScheduleRead,
    operation_id="create_pm_schedule",
    openapi_extra=agent_action(
        "other",
        brief="Adds a recurring PM schedule to one unit; next due miles default to odometer + interval. Sends nothing. delete_pm_schedule removes it.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "service_type_id": "Optional id from list_service_types. A maintenance record with the same service type then advances this schedule.",
            "service_name": "Name of the recurring service shown on the schedule, e.g. 'Oil change' or 'DOT annual inspection'.",
            "interval_miles": "Miles between services, whole number, e.g. 15000. When set on a new schedule and next_due_miles is omitted, next due = current odometer + this.",
            "interval_days": "Days between services, whole number. Next due date is derived from the last service date (or today) when not given. Alerts run on whichever of miles and days is due first.",
            "due_soon_threshold_miles": "Miles before next_due_miles at which the schedule counts as due soon. Default 1000.",
            "last_service_miles": "Odometer reading in miles at the last service.",
            "last_service_date": "Date of the last service, ISO YYYY-MM-DD.",
            "next_due_miles": "Odometer reading in miles at which the service is next due (an absolute reading, not miles remaining).",
            "next_due_date": "Date the service is next due, ISO YYYY-MM-DD.",
            "status": "Ignored: the status is computed from next due miles and date on every change.",
            "is_enabled": "false pauses the schedule without deleting it. Default true.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_pm_schedule(
    vehicle: VehicleDep,
    client: ClientDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: PMScheduleCreate,
):
    # Read before the try: once a flush fails the session is rolled back and
    # every loaded instance expires, so touching ``vehicle.id`` in the except
    # branch raised again — out of the handler, as a bare "Internal Server
    # Error" with the real cause lost (seen on production 2026-10-13).
    vehicle_id = vehicle.id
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
        return PMScheduleRead.model_validate(schedule)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        await db.rollback()
        logger.exception(
            "create_pm_schedule_failed", vehicle_id=vehicle_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create PM schedule: {exc}",
        ) from exc


@vehicle_router.put(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    response_model=PMScheduleRead,
    operation_id="update_pm_schedule",
    openapi_extra=agent_action(
        "other",
        brief="Edits a unit's PM schedule; changing interval_miles recomputes next due miles from the last service. To log a service that was done: create_maintenance_record.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "pm_schedule_id": "Id of the PM schedule; find it with list_pm_schedules.",
            "service_name": "Name of the recurring service shown on the schedule, e.g. 'Oil change' or 'DOT annual inspection'.",
            "interval_miles": "Miles between services, whole number, e.g. 15000. When set on a new schedule and next_due_miles is omitted, next due = current odometer + this.",
            "interval_days": "Days between services, whole number. Next due date is derived from the last service date (or today) when not given. Alerts run on whichever of miles and days is due first.",
            "due_soon_threshold_miles": "Miles before next_due_miles at which the schedule counts as due soon. Default 1000.",
            "last_service_miles": "Odometer reading in miles at the last service.",
            "last_service_date": "Date of the last service, ISO YYYY-MM-DD.",
            "next_due_miles": "Odometer reading in miles at which the service is next due (an absolute reading, not miles remaining).",
            "next_due_date": "Date the service is next due, ISO YYYY-MM-DD.",
            "status": "Ignored: the status is computed from next due miles and date on every change.",
            "is_enabled": "false pauses the schedule without deleting it. Default true.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def update_pm_schedule(
    schedule: PMScheduleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: PMScheduleUpdate,
):
    schedule_id = schedule.id
    try:
        updated = await fleet_service.update_pm_schedule(
            db,
            actor=current_user,
            schedule=schedule,
            data=data.model_dump(exclude_unset=True),
        )
        await db.commit()
        await db.refresh(updated)
        return PMScheduleRead.model_validate(updated)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        await db.rollback()
        logger.exception(
            "update_pm_schedule_failed", schedule_id=schedule_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update PM schedule: {exc}",
        ) from exc


@vehicle_router.delete(
    "/{vehicle_id}/pm-schedules/{pm_schedule_id}",
    status_code=204,
    operation_id="delete_pm_schedule",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a vehicle's preventive-maintenance schedule; reminders stop. No undo. Confirm with the user first.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "pm_schedule_id": "Id of the schedule; list_pm_schedules.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def delete_pm_schedule(
    schedule: PMScheduleDep,
    db: AsyncSessionDep,
):
    schedule_id, client_id = schedule.id, schedule.client_id
    try:
        await db.delete(schedule)
        await db.flush()
        # Its alerts go with it; the FK only nulls their schedule id.
        if MAINTENANCE_ALERT_SYNC_IN_CORE:
            await fleet_service.sync_maintenance_alerts(db, client_id=client_id)
        await db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        await db.rollback()
        logger.exception(
            "delete_pm_schedule_failed", schedule_id=schedule_id, error=str(exc)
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
    openapi_extra=agent_brief(
        "Service history for one unit, newest first (date, type, odometer, cost, notes). Open or planned repair jobs are work orders: list_vehicle_work_orders.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Logs a completed service on a unit; raises its odometer if higher and advances a matching PM schedule. Sends nothing. For a job still to do: create_work_order.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "performed_at": "When the service was done, ISO 8601 datetime, e.g. 2026-10-01T09:00:00Z.",
            "service_type_id": "Optional id from list_service_types; moves the unit's PM schedule of that type forward.",
            "work_order_id": "Optional id of the work order this service completes; find it with list_work_orders. Does not close the work order.",
            "odometer_miles": "Odometer reading in miles at service. If above the unit's current reading, it becomes the current reading.",
            "description": "What was done, in the user's words.",
            "cost_total": "Total cost in US dollars, e.g. 245.50. Default 0.",
        },
    ),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def create_maintenance_record(
    vehicle: VehicleDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
    data: MaintenanceRecordCreate,
):
    vehicle_id = vehicle.id
    try:
        record = await fleet_service.create_maintenance_record(
            db,
            actor=current_user,
            vehicle=vehicle,
            data=data.model_dump(),
        )
        await db.commit()
        await db.refresh(record)
        return MaintenanceRecordRead.model_validate(record)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        await db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        await db.rollback()
        logger.exception(
            "create_maintenance_record_failed", vehicle_id=vehicle_id, error=str(exc)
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
    openapi_extra=agent_brief(
        "Carrier-wide maintenance work orders (status, priority, unit, costs), filterable. One unit: list_vehicle_work_orders. Defect-driven ones: list_dvir_defects.",
        params={
            "status": "open, in_progress, completed or cancelled.",
            "priority": "low, medium, high or critical.",
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "search": "Text matched against the work order title and its number (e.g. WO-0042).",
            "size": "Page size, 1 to 100. Default 50.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Work orders for one unit, newest first, optionally by status. Carrier-wide or by priority or text: list_work_orders.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "status": "open, in_progress, completed or cancelled.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Opens a maintenance work order on a unit and notifies the carrier's fleet staff in-app. Contacts no shop and pays nothing. complete_work_order closes it.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "title": "Short job title, e.g. 'Replace steer tires'.",
            "description": "What is wrong or what needs doing, in the user's words.",
            "priority": "low, medium, high or critical. Default medium. A critical work order that is open raises an urgent alert.",
            "assigned_to": "Free text: the mechanic or shop person doing the work. Not a user id.",
            "vendor_name": "Outside shop or vendor doing the work, free text.",
            "estimated_cost": "Quoted cost in US dollars, e.g. 245.50.",
            "actual_cost": "Final cost in US dollars, e.g. 245.50.",
            "odometer_at_service": "Odometer reading in miles when the work is done.",
            "status": "Starting status, normally open (default). Later moves use change_work_order_status.",
            "source": "Leave out: manual is the default, and system or dvir_defect are set by the platform when it raises the job.",
        },
    ),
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
    openapi_extra=agent_brief(
        "One work order in full: status, priority, costs, vendor, resolution notes, days open, overdue flag. Its status trail: list_work_order_status_events.",
        params={
            "work_order_id": "Id of the work order; find it with list_work_orders."
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Edits a work order's details (title, priority, assignee, vendor, costs, notes). Does NOT change status: use change_work_order_status or complete_work_order.",
        params={
            "work_order_id": "Id of the work order; find it with list_work_orders.",
            "title": "Short job title, e.g. 'Replace steer tires'.",
            "description": "What is wrong or what needs doing, in the user's words.",
            "priority": "low, medium, high or critical. Default medium. A critical work order that is open raises an urgent alert.",
            "assigned_to": "Free text: the mechanic or shop person doing the work. Not a user id.",
            "vendor_name": "Outside shop or vendor doing the work, free text.",
            "estimated_cost": "Quoted cost in US dollars, e.g. 245.50.",
            "actual_cost": "Final cost in US dollars, e.g. 245.50.",
            "odometer_at_service": "Odometer reading in miles when the work is done.",
            "resolution_notes": "What was done to fix it. Replaced as a whole, not appended.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Moves a work order open to in_progress, then completed or cancelled; no way back, and open cannot jump to completed. complete_work_order adds notes and cost.",
        params={
            "work_order_id": "Id of the work order; find it with list_work_orders.",
            "to_status": "Target status: from open only in_progress or cancelled; from in_progress only completed or cancelled. Completed and cancelled are final.",
            "note": "Why the status changed, kept on the status trail. Optional.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Closes an in-progress work order as completed, with optional notes and final cost. Refused while open (start it first) or once closed; cannot be reopened.",
        params={
            "work_order_id": "Id of the work order; find it with list_work_orders.",
            "resolution_notes": "What was done. Replaces any existing resolution notes; left out keeps them.",
            "actual_cost": "Final cost in US dollars, e.g. 245.50. Left out keeps the existing actual cost.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Status trail of one work order (from, to, note, who, when), newest first.",
        params={
            "work_order_id": "Id of the work order; find it with list_work_orders."
        },
    ),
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
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a maintenance work order. No undo. Finishing one is complete_work_order. Confirm with the user first.",
        params={"work_order_id": "Id of the work order; list_work_orders."},
    ),
    dependencies=[Depends(require_carrier_permission("fleet.manage"))],
)
async def delete_work_order(
    wo: WorkOrderDep,
    db: AsyncSessionDep,
):
    wo_id, client_id = wo.id, wo.client_id
    try:
        # A defect waiting on this repair goes back to acknowledged: the FK
        # nulls its work_order_id, and left at work_order_created it claimed a
        # repair that no longer exists and could never get another.
        defects = await db.exec(
            select(DVIRDefect).where(
                DVIRDefect.client_id == client_id,
                DVIRDefect.work_order_id == wo_id,
                DVIRDefect.status == DVIRDefectStatus.work_order_created,
            )
        )
        for defect in defects.all():
            defect.status = DVIRDefectStatus.acknowledged
            defect.work_order_id = None
            db.add(defect)
        await db.delete(wo)
        await db.flush()
        if MAINTENANCE_ALERT_SYNC_IN_CORE:
            await fleet_service.sync_maintenance_alerts(db, client_id=client_id)
        await db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        await db.rollback()
        logger.exception(
            "delete_work_order_failed", work_order_id=wo_id, error=str(exc)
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
    openapi_extra=agent_brief(
        "Carrier-wide maintenance alerts (PM due soon/overdue, urgent or overdue work orders), newest first, with read state. Refresh: recompute_maintenance_alerts.",
        params={
            "unread_only": "true returns only alerts not yet marked read. Default false.",
            "type": "pm_due_soon, pm_overdue, work_order_urgent or work_order_overdue.",
            "severity": "info, warning or critical.",
        },
    ),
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
    openapi_extra=agent_action(
        "acknowledge_alert",
        brief="Marks one maintenance alert read or unread. Changes nothing else: the PM schedule or work order behind it stays as is.",
        params={
            "alert_id": "Id of the alert; find it with list_maintenance_alerts.",
            "is_read": "true marks the alert read, false marks it unread.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Rebuilds the carrier's maintenance alerts from current PM schedules and open work orders: adds new, clears resolved. Sends nothing; safe to repeat.",
    ),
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
    openapi_extra=agent_brief(
        "The fixed 15-item DVIR checklist (brakes, lights, tires, ...) with the item keys create_dvir_report expects. Same for every carrier."
    ),
    dependencies=[Depends(require_carrier_permission("fleet.view"))],
)
async def get_dvir_template():
    return {"items": DEFAULT_DVIR_CHECKLIST}


@client_router.get(
    "/dvir",
    response_model=FleetPage[DVIRReportRead],
    operation_id="list_dvir_reports",
    openapi_extra=agent_brief(
        "Carrier-wide DVIR inspection reports with unit, driver, defect count; filter by unit or status. One unit: list_vehicle_dvir_reports. Defects: list_dvir_defects.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "status": "satisfactory, defects_noted or defects_corrected.",
            "size": "Page size, 1 to 100. Default 50.",
        },
    ),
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
    openapi_extra=agent_brief(
        "DVIR reports for one unit, newest first, without driver name or defect count. Carrier-wide or filtered by status: list_dvir_reports.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles."
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Files a DVIR for a unit. Each item marked defect creates a defect plus an open work order automatically; a higher odometer updates the unit. Sends nothing.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "driver_id": "Id of the driver who did the inspection; find it with list_drivers. Must belong to this carrier. Optional.",
            "inspection_type": "pre_trip (default), post_trip or en_route.",
            "odometer": "Odometer reading in miles at inspection. If higher than the unit's current reading it becomes the current reading.",
            "location": "Where the inspection was done, free text.",
            "notes": "General remarks on the inspection.",
            "driver_signature": "Driver's signature as text (typed name). Optional.",
            "items": "Checklist rows: each {item_key, item_label, status ok or defect, comment}. item_key values come from get_dvir_template. Every defect row opens a defect and a work order.",
        },
    ),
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
    openapi_extra=agent_brief(
        "One DVIR in full: type, condition, status, odometer, signatures, unit, driver name, defect count. Checklist rows: list_dvir_items.",
        params={
            "dvir_id": "Id of the DVIR (driver vehicle inspection report); find it with list_dvir_reports."
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Sets a DVIR's status (satisfactory, defects_noted, defects_corrected), mechanic signature or certified time. Not items or defects: update_dvir_defect.",
        params={
            "dvir_id": "Id of the DVIR (driver vehicle inspection report); find it with list_dvir_reports.",
            "status": "satisfactory, defects_noted or defects_corrected.",
            "mechanic_signature": "Mechanic's signature as text (typed name) certifying the repairs.",
            "certified_at": "When the mechanic certified it, ISO 8601 datetime, e.g. 2026-10-01T09:00:00Z.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Checklist rows of one DVIR (item key, label, ok or defect, comment). Defects raised from them: list_dvir_defects_by_inspection.",
        params={
            "dvir_id": "Id of the DVIR (driver vehicle inspection report); find it with list_dvir_reports."
        },
    ),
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
    openapi_extra=agent_brief(
        "Defects raised by one DVIR, oldest first, with severity, repair flag, status and work_order_id. All carrier defects: list_dvir_defects.",
        params={
            "dvir_id": "Id of the DVIR (driver vehicle inspection report); find it with list_dvir_reports."
        },
    ),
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
    openapi_extra=agent_brief(
        "Carrier-wide DVIR defects, newest first, filter by status or unit, with severity and linked work order. One inspection: list_dvir_defects_by_inspection.",
        params={
            "status": "open, acknowledged, work_order_created or resolved.",
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Advances a DVIR defect's status open, acknowledged, then resolved (one step, no way back) or sets requires_repair. Repair job: create_work_order_from_defect.",
        params={
            "defect_id": "Id of the defect; find it with list_dvir_defects.",
            "status": "Next status: open can go only to acknowledged; acknowledged to work_order_created or resolved; work_order_created to resolved.",
            "requires_repair": "Whether the defect needs repair. Refused once a work order exists for it.",
        },
    ),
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
    openapi_extra=agent_action(
        "other",
        brief="Opens a work order from a DVIR defect (priority from severity), links it, sets the defect to work_order_created, notifies fleet staff. Refused if one exists.",
        params={
            "defect_id": "Id of the defect; find it with list_dvir_defects. Must not already have a work order."
        },
    ),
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
    openapi_extra=agent_brief(
        "Most recent DVIR defects for one unit, newest first (default 5). Carrier-wide or filtered by status: list_dvir_defects.",
        params={
            "vehicle_id": "Id of the vehicle (tractor or trailer); find it with list_vehicles.",
            "limit": "How many defects to return, newest first. Default 5.",
        },
    ),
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
    openapi_extra=agent_brief(
        "Decodes a VIN via NHTSA's public lookup: year, make, model, body, GVWR, fuel. Read-only, free; changes no vehicle. Feed it to create_vehicle/update_vehicle.",
        params={
            "vin": "The VIN as printed on the registration or door sticker: letters and digits only (spaces are ignored, case does not matter)."
        },
    ),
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
