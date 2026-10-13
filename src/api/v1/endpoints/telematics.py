"""Live fleet telematics (read-only) - locations, HOS, DVIRs, fault codes, rosters.

Thin over ``fleetmule_core.services.telematics_service``: it resolves the
carrier's connected Samsara / Motive (and, for roster search, Datatruck /
QuickManage) integrations, calls the vendor, and returns provider-agnostic rows
with the vendor ids next to the Fleetmule driver / vehicle ids.

These are the live counterpart of the stored safety-event data, so they share
the ``safety.view`` permission and the router-level ``agent:safety`` /
``agent:fleet`` tags that put them in Molly's tool manifest. Every route is a
GET and none writes anything, here or at the vendor.

A carrier with no connected integration is not an error: the answer is 200 with
``connected_providers: []`` and a ``hint``. A provider that cannot be read
(token missing a scope, outage, rate limit) is a ``warnings`` entry naming what
to fix, and the other providers' rows are still returned.
"""

from datetime import UTC, datetime
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.services import telematics_service
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.telematics import (
    DvirsResponse,
    FaultCodesResponse,
    FleetAssetSearchResponse,
    HosClocksResponse,
    HosLogsResponse,
    VehicleLocationsResponse,
)

router = APIRouter()
logger = structlog.get_logger(__name__)

_PERMISSION = "safety.view"


def _aware(value: datetime | None) -> datetime | None:
    """A time with no zone means UTC (the convention of the other routes)."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _explain_empty(result: Any) -> Any:
    """When nothing came back because providers failed, say why in ``hint``."""
    if result.warnings and not result.data and not result.hint:
        result.hint = " ".join(w.message for w in result.warnings)
    return result


async def _require_driver(db: AsyncSessionDep, client_id: int, driver_id: int) -> None:
    found = await db.exec(
        select(Driver.id).where(Driver.id == driver_id, Driver.client_id == client_id)
    )
    if found.first() is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Driver not found")


async def _require_vehicle(
    db: AsyncSessionDep, client_id: int, vehicle_id: int
) -> None:
    found = await db.exec(
        select(Vehicle.id).where(
            Vehicle.id == vehicle_id, Vehicle.client_id == client_id
        )
    )
    if found.first() is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Vehicle not found")


@router.get(
    "/vehicles/locations",
    response_model=VehicleLocationsResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="get_vehicle_locations",
    openapi_extra=agent_brief(
        "Where the trucks are now: last known GPS position, speed and address per vehicle from the connected Samsara/Motive. Not trip history.",
        params={
            "vehicle_id": "Only this Fleetmule vehicle; find the id with list_vehicles.",
            "q": "Filter by unit number, driver name or address text, e.g. '1042' or 'Reno'.",
            "limit": "Max rows, 1-200 (default 50).",
        },
    ),
)
async def get_vehicle_locations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle_id: int | None = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> Any:
    """Last known location of the carrier's vehicles from live telematics.

    Use this for "where is truck 1042?" or "which trucks are near Reno?". With no
    Samsara/Motive integration it answers empty with a ``hint`` - tell the user
    to connect one in Carrier Integrations rather than retrying.

    Each row has the provider, the vendor's vehicle id, the Fleetmule
    ``vehicle_id`` when the unit number matches one, latitude/longitude, speed in
    mph, the reverse-geocoded address and when the point was recorded
    (``located_at``, ISO 8601 with timezone). Motive rows also name the current
    driver. Positions are cached for about 45 seconds per carrier.

    A unit number used by more than one active Fleetmule unit is not linked to a
    ``vehicle_id`` (a warning says so).
    """
    if vehicle_id is not None:
        await _require_vehicle(db, client.id, vehicle_id)
    result = await telematics_service.get_vehicle_locations(
        db, client.id, vehicle_id=vehicle_id, q=q, limit=limit
    )
    return _explain_empty(result)


@router.get(
    "/hos/clocks",
    response_model=HosClocksResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="list_hos_clocks",
    openapi_extra=agent_brief(
        "Hours-of-service clocks now: duty status and remaining drive, shift and cycle minutes per driver from the connected ELD. Not past logs.",
        params={
            "driver_id": "Only this Fleetmule driver; find the id with list_drivers. The driver must be matched to the ELD driver.",
            "limit": "Max rows, 1-200 (default 50).",
        },
    ),
)
async def list_hos_clocks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> Any:
    """Current HOS clocks: who can still drive, and for how long.

    Durations are whole minutes remaining (``drive_remaining_minutes``,
    ``shift_remaining_minutes``, ``cycle_remaining_minutes``); a value of 0 with
    a violation field set means the driver is out of hours. ``duty_status`` is
    the ELD's current status (driving, onDuty, offDuty, sleeperBed ...). Without
    ``driver_id`` it returns every driver the ELD reports on, up to ``limit``.

    A driver not yet matched to an ELD driver returns a ``driver_not_mapped``
    warning - the carrier fixes that with the driver sync in Carrier
    Integrations. Cached for about 45 seconds.
    """
    if driver_id is not None:
        await _require_driver(db, client.id, driver_id)
    result = await telematics_service.get_hos_clocks(
        db, client.id, driver_id=driver_id, limit=limit
    )
    return _explain_empty(result)


@router.get(
    "/hos/logs",
    response_model=HosLogsResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="list_hos_logs",
    openapi_extra=agent_brief(
        "One driver's ELD duty-status entries (driving, on duty, sleeper...) over up to 8 days, default last 24h. Needs driver_id; not live clocks.",
        params={
            "driver_id": "Fleetmule driver id (required); find it with list_drivers. Must be matched to the ELD driver.",
            "start": "Window start, ISO 8601, e.g. '2026-10-12T00:00:00Z'. No zone means UTC. Default: 24h before end.",
            "end": "Window end, ISO 8601, same format. Default: now. The window may not exceed 8 days.",
            "limit": "Max entries, 1-500 (default 100).",
        },
    ),
)
async def list_hos_logs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> Any:
    """A driver's duty-status history from the ELD.

    Each entry is one stretch of a duty status with ``start_time`` / ``end_time``
    (ISO 8601, UTC), vehicle, location and remark; entries with
    ``is_violation: true`` are HOS violations (Motive). The window defaults to the
    last 24 hours and may not exceed 8 days (422 otherwise). Vendors can lag a
    day or two on logs from the driver app, so very recent entries may be
    incomplete.
    """
    await _require_driver(db, client.id, driver_id)
    try:
        result = await telematics_service.get_hos_logs(
            db,
            client.id,
            driver_id=driver_id,
            start=_aware(start),
            end=_aware(end),
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return _explain_empty(result)


@router.get(
    "/dvirs",
    response_model=DvirsResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="list_dvirs",
    openapi_extra=agent_brief(
        "Driver vehicle inspection reports (DVIRs) from the ELD since a date, newest first, with defects. Read-only; cannot sign or resolve a DVIR.",
        params={
            "since": "Earliest inspection time, ISO 8601, e.g. '2026-10-06T00:00:00Z'. No zone means UTC. Default 7 days ago; max 31 days back (older is clamped, with a warning); not in the future.",
            "vehicle_id": "Only this Fleetmule vehicle; find the id with list_vehicles.",
            "defects_only": "True returns only reports with at least one defect.",
            "limit": "Max rows, 1-200 (default 50).",
        },
    ),
)
async def list_dvirs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    since: datetime | None = None,
    vehicle_id: int | None = None,
    defects_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> Any:
    """Recent DVIRs: pre-/post-trip inspections and what was found wrong.

    Each report has the vehicle (``unit_number``, ``vehicle_id``), the driver when
    the ELD names one, ``inspected_at``, the vendor ``status`` (safe / unsafe /
    resolved on Samsara) and ``defects`` with category, notes and whether each is
    resolved. Use ``defects_only=true`` for "which trucks have open inspection
    problems?". Samsara needs both the "Read DVIRs" and "Read Defects" token
    scopes for defect detail; without the second the DVIRs still come back
    with a ``missing_scope`` warning and defect counts only.
    """
    if vehicle_id is not None:
        await _require_vehicle(db, client.id, vehicle_id)
    try:
        result = await telematics_service.get_dvirs(
            db,
            client.id,
            since=_aware(since),
            vehicle_id=vehicle_id,
            defects_only=defects_only,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    return _explain_empty(result)


@router.get(
    "/fault-codes",
    response_model=FaultCodesResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="list_fault_codes",
    openapi_extra=agent_brief(
        "Engine diagnostic fault codes (check-engine, J1939/OBD) per truck from the connected ELD. Not maintenance work orders or PM schedules.",
        params={
            "vehicle_id": "Only this Fleetmule vehicle; find the id with list_vehicles.",
            "active_only": "True (default) returns open/current codes; false adds closed Motive codes.",
            "limit": "Max rows, 1-300 (default 100).",
        },
    ),
)
async def list_fault_codes(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle_id: int | None = None,
    active_only: bool = True,
    limit: Annotated[int, Query(ge=1, le=300)] = 100,
) -> Any:
    """Fault codes the trucks are reporting.

    Each row has the vehicle, the ``code`` (for J1939 "SPN x / FMI y", for OBD-II
    the DTC like P0420), a ``description`` when the vendor gives one, the
    ``source``, ``severity`` and ``status`` (open/closed on Motive; Samsara reports
    only what is currently active), first/last observed times and occurrence
    count. Samsara has no history here - it is a current snapshot. With
    ``active_only`` Motive open codes are looked up over the last 90 days.
    """
    if vehicle_id is not None:
        await _require_vehicle(db, client.id, vehicle_id)
    result = await telematics_service.get_fault_codes(
        db,
        client.id,
        vehicle_id=vehicle_id,
        active_only=active_only,
        limit=limit,
    )
    return _explain_empty(result)


@router.get(
    "/assets/search",
    response_model=FleetAssetSearchResponse,
    dependencies=[Depends(require_carrier_permission(_PERMISSION))],
    operation_id="search_fleet_assets",
    openapi_extra=agent_brief(
        "Finds a driver, truck or trailer in the connected Samsara/Motive/Datatruck/QuickManage rosters by name, unit, VIN or plate. Not Fleetmule's own records.",
        params={
            "q": "Text to find: a name, unit number, VIN or plate (2-100 characters).",
            "type": "What to look for: driver, truck or trailer (default truck).",
            "limit": "Max rows, 1-50 (default 25).",
        },
    ),
)
async def search_fleet_assets(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    q: Annotated[str, Query(min_length=2, max_length=100)],
    asset_type: Annotated[
        str, Query(alias="type", pattern="^(driver|truck|trailer)$")
    ] = "truck",
    limit: Annotated[int, Query(ge=1, le=50)] = 25,
) -> Any:
    """Look an asset up in the carrier's fleet systems.

    Searches the rosters of every connected fleet system (Samsara, Motive,
    Datatruck, QuickManage) and returns matches with the system's own id plus the
    Fleetmule ``driver_id`` / ``vehicle_id`` when one is linked. Use it to
    resolve "unit 1042" or "Maria Lopez" to an id, then call the other routes.
    Samsara has no trailer roster here. Rosters are cached for about 5 minutes.
    """
    result = await telematics_service.search_assets(
        db,
        client.id,
        q=q,
        asset_type=asset_type,  # type: ignore[arg-type]
        limit=limit,
    )
    return _explain_empty(result)
