"""Global carrier search endpoint.

GET /api/v1/carriers/{client_id}/search?q=<query>&type=<driver|vehicle>&limit=<n>
GET /api/v1/search?q=<query>&type=<driver|vehicle>&limit=<n>

Searches across Driver and Vehicle entities for a given carrier (or across ALL
carriers the user belongs to), returning typed results suitable for a command
palette UI.
"""

from typing import Annotated, Literal

import structlog
from fastapi import APIRouter, Query
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, Vehicle
from sqlalchemy import func
from sqlmodel import or_, select

from src.api.deps import AsyncSessionDep, CarrierScope, ClientDep, CurrentUser
from src.schemas.search import SearchResponse, SearchResultItem

logger = structlog.get_logger(__name__)

router = APIRouter()
global_router = APIRouter()


_escape_ilike = escape_ilike  # re-export for backwards compat


def _build_driver_result(
    driver: Driver, client_id: int, carrier_name: str | None = None
) -> SearchResultItem:
    """Build a SearchResultItem from a Driver instance."""
    title = f"{driver.first_name} {driver.last_name}"

    subtitle_parts = []
    if driver.license_number:
        subtitle_parts.append(f"CDL: {driver.license_number}")
    if driver.email:
        subtitle_parts.append(driver.email)
    subtitle = " | ".join(subtitle_parts) if subtitle_parts else None

    return SearchResultItem(
        entity_type="driver",
        id=driver.id,
        title=title,
        subtitle=subtitle,
        status=driver.status.value if driver.status else None,
        lifecycle_stage=(
            driver.lifecycle_stage.value if driver.lifecycle_stage else None
        ),
        url=f"/carriers/{client_id}/drivers/{driver.id}",
        archived=driver.archived_at is not None,
        carrier_id=client_id,
        carrier_name=carrier_name,
        email=driver.email,
        phone=driver.phone,
    )


def _build_vehicle_result(
    vehicle: Vehicle, client_id: int, carrier_name: str | None = None
) -> SearchResultItem:
    """Build a SearchResultItem from a Vehicle instance."""
    year_make_model_parts = []
    if vehicle.year:
        year_make_model_parts.append(str(vehicle.year))
    if vehicle.make:
        year_make_model_parts.append(vehicle.make)
    if vehicle.model:
        year_make_model_parts.append(vehicle.model)

    if year_make_model_parts:
        title = f"{vehicle.unit_number} | {' '.join(year_make_model_parts)}"
    else:
        title = vehicle.unit_number

    subtitle_parts = []
    if vehicle.vin:
        subtitle_parts.append(f"VIN: {vehicle.vin}")
    if vehicle.license_plate:
        subtitle_parts.append(f"Plate: {vehicle.license_plate}")
    subtitle = " | ".join(subtitle_parts) if subtitle_parts else None

    return SearchResultItem(
        entity_type="vehicle",
        id=vehicle.id,
        title=title,
        subtitle=subtitle,
        status=vehicle.status.value if vehicle.status else None,
        lifecycle_stage=None,
        url=f"/carriers/{client_id}/vehicles/{vehicle.id}",
        archived=vehicle.archived_at is not None,
        carrier_id=client_id,
        carrier_name=carrier_name,
    )


@router.get("/", response_model=SearchResponse)
async def search_carrier(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    q: Annotated[str, Query(min_length=2, max_length=200)],
    entity_type: Annotated[
        Literal["driver", "vehicle"] | None, Query(alias="type")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> SearchResponse:
    """Search across drivers and vehicles for a carrier.

    Returns typed results suitable for a command palette UI. Drivers are
    returned first, then vehicles. Each entity type is independently limited
    by the ``limit`` parameter. All statuses are included — archived entities
    are also returned.

    No carrier-tier permission gate — any authenticated user with carrier
    access (via ``ClientDep``) can search. This is intentional: the search
    palette is a navigation aid, not a privileged operation.
    """
    pattern = f"%{_escape_ilike(q)}%"
    results: list[SearchResultItem] = []

    # --- Driver search ---
    if entity_type in (None, "driver"):
        full_name = func.concat(Driver.first_name, " ", Driver.last_name)
        driver_stmt = (
            select(Driver)
            .where(Driver.client_id == client.id)
            .where(
                or_(
                    Driver.first_name.ilike(pattern),
                    Driver.last_name.ilike(pattern),
                    full_name.ilike(pattern),
                    Driver.email.ilike(pattern),
                    Driver.phone.ilike(pattern),
                    Driver.license_number.ilike(pattern),
                )
            )
            .limit(limit)
        )
        driver_rows = await db.exec(driver_stmt)
        drivers = driver_rows.all()
        for driver in drivers:
            results.append(
                _build_driver_result(driver, client.id, carrier_name=client.name)
            )

    # --- Vehicle search ---
    if entity_type in (None, "vehicle"):
        vehicle_stmt = (
            select(Vehicle)
            .where(Vehicle.client_id == client.id)
            .where(
                or_(
                    Vehicle.unit_number.ilike(pattern),
                    Vehicle.vin.ilike(pattern),
                    Vehicle.make.ilike(pattern),
                    Vehicle.model.ilike(pattern),
                    Vehicle.license_plate.ilike(pattern),
                )
            )
            .limit(limit)
        )
        vehicle_rows = await db.exec(vehicle_stmt)
        vehicles = vehicle_rows.all()
        for vehicle in vehicles:
            results.append(
                _build_vehicle_result(vehicle, client.id, carrier_name=client.name)
            )

    logger.info(
        "carrier_search",
        client_id=client.id,
        query=q,
        entity_type=entity_type,
        result_count=len(results),
    )

    return SearchResponse(
        results=results,
        query=q,
        count=len(results),
    )


@global_router.get("/", response_model=SearchResponse)
async def search_global(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    q: Annotated[str, Query(min_length=2, max_length=200)],
    entity_type: Annotated[
        Literal["driver", "vehicle"] | None, Query(alias="type")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> SearchResponse:
    """Search across drivers and vehicles for all carriers the user belongs to.

    Returns typed results suitable for a command palette UI. Each result
    includes ``carrier_id`` and ``carrier_name`` so the caller can display
    which carrier each result belongs to.

    Drivers are returned before vehicles. Each entity type is independently
    limited by the ``limit`` parameter. All statuses are included — archived
    entities are also returned.

    No explicit permission gate is needed — ``CarrierScope`` already restricts
    results to the carrier IDs the current user is a member of. A user with
    zero carrier memberships receives an empty response.

    .. note::

        System admins (``super_admin`` / ``admin``) with no explicit carrier
        memberships receive an empty result — ``CarrierScope`` does **not**
        bypass the membership check.  Use the per-carrier endpoint
        (``GET /carriers/{client_id}/search``) for admin-scoped queries.
    """
    if not carrier_ids:
        logger.info(
            "global_search_no_carriers",
            user_id=current_user.id,
            query=q,
        )
        return SearchResponse(results=[], query=q, count=0)

    # Fetch carrier names once so we can annotate each result.
    carrier_stmt = select(Client).where(Client.id.in_(carrier_ids))
    carrier_rows = await db.exec(carrier_stmt)
    carrier_map: dict[int, str] = {c.id: c.name for c in carrier_rows.all()}

    pattern = f"%{_escape_ilike(q)}%"
    results: list[SearchResultItem] = []

    # --- Driver search across all accessible carriers ---
    if entity_type in (None, "driver"):
        full_name = func.concat(Driver.first_name, " ", Driver.last_name)
        driver_stmt = (
            select(Driver)
            .where(Driver.client_id.in_(carrier_ids))
            .where(
                or_(
                    Driver.first_name.ilike(pattern),
                    Driver.last_name.ilike(pattern),
                    full_name.ilike(pattern),
                    Driver.email.ilike(pattern),
                    Driver.phone.ilike(pattern),
                    Driver.license_number.ilike(pattern),
                )
            )
            .limit(limit)
        )
        driver_rows = await db.exec(driver_stmt)
        for driver in driver_rows.all():
            results.append(
                _build_driver_result(
                    driver,
                    driver.client_id,
                    carrier_name=carrier_map.get(driver.client_id),
                )
            )

    # --- Vehicle search across all accessible carriers ---
    if entity_type in (None, "vehicle"):
        vehicle_stmt = (
            select(Vehicle)
            .where(Vehicle.client_id.in_(carrier_ids))
            .where(
                or_(
                    Vehicle.unit_number.ilike(pattern),
                    Vehicle.vin.ilike(pattern),
                    Vehicle.make.ilike(pattern),
                    Vehicle.model.ilike(pattern),
                    Vehicle.license_plate.ilike(pattern),
                )
            )
            .limit(limit)
        )
        vehicle_rows = await db.exec(vehicle_stmt)
        for vehicle in vehicle_rows.all():
            results.append(
                _build_vehicle_result(
                    vehicle,
                    vehicle.client_id,
                    carrier_name=carrier_map.get(vehicle.client_id),
                )
            )

    logger.info(
        "global_search",
        user_id=current_user.id,
        carrier_count=len(carrier_ids),
        query=q,
        entity_type=entity_type,
        result_count=len(results),
    )

    return SearchResponse(
        results=results,
        query=q,
        count=len(results),
    )
