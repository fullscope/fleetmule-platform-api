"""Admin carriers router — super-admin panel endpoints.

Mounted at:
- ``/api/v1/admin/carriers`` — list all carriers with search, sort, pagination
- ``/api/v1/admin/statistics``  — aggregate platform statistics

These endpoints bypass carrier membership checks and require ``super_admin``
system role.  They must NOT be exposed to MCP sub-agents.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, Query
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage, Vehicle, VehicleStatus
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy import distinct, func
from sqlmodel import col, select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.admin import PlatformStatistics
from src.schemas.carrier import AdminCarrierRead

log = structlog.get_logger()

router = APIRouter()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _build_admin_carrier_read_bulk(
    db: AsyncSessionDep,
    carriers: list[Client],
) -> list[AdminCarrierRead]:
    """Build AdminCarrierRead items for a page of carriers.

    Uses 3 GROUP BY queries (drivers, vehicles, member counts) to avoid
    N+1 patterns.
    """
    if not carriers:
        return []

    carrier_ids = [c.id for c in carriers]

    driver_counts_stmt = (
        select(col(Driver.client_id), func.count().label("cnt"))
        .where(
            col(Driver.client_id).in_(carrier_ids),
            Driver.lifecycle_stage == LifecycleStage.active,
            Driver.archived_at.is_(None),
        )
        .group_by(col(Driver.client_id))
    )
    vehicle_counts_stmt = (
        select(col(Vehicle.client_id), func.count().label("cnt"))
        .where(
            col(Vehicle.client_id).in_(carrier_ids),
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
        .group_by(col(Vehicle.client_id))
    )
    member_counts_stmt = (
        select(
            UserCarrierRole.carrier_id,
            func.count(distinct(UserCarrierRole.user_id)).label("cnt"),
        )
        .where(col(UserCarrierRole.carrier_id).in_(carrier_ids))
        .group_by(UserCarrierRole.carrier_id)
    )

    driver_rows = (await db.execute(driver_counts_stmt)).all()
    vehicle_rows = (await db.execute(vehicle_counts_stmt)).all()
    member_rows = (await db.execute(member_counts_stmt)).all()

    driver_counts: dict[int, int] = {row[0]: row[1] for row in driver_rows}
    vehicle_counts: dict[int, int] = {row[0]: row[1] for row in vehicle_rows}
    member_counts: dict[int, int] = {row[0]: row[1] for row in member_rows}

    return [
        AdminCarrierRead(
            **c.model_dump(),
            active_driver_count=driver_counts.get(c.id, 0),
            active_vehicle_count=vehicle_counts.get(c.id, 0),
            member_count=member_counts.get(c.id, 0),
        )
        for c in carriers
    ]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/carriers", response_model=FleetPage[AdminCarrierRead])
async def list_all_carriers(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=200),
) -> Any:
    """List all carriers on the platform (super_admin only).

    Unlike the regular ``/carriers`` endpoint, this does NOT filter by
    carrier membership — super admins can see every carrier.
    Supports full-text search on name and USDOT number.
    """
    stmt = select(Client).where(Client.deleted_at.is_(None))

    if search:
        search_term = f"%{escape_ilike(search)}%"
        stmt = stmt.where(
            col(Client.name).ilike(search_term)
            | col(Client.usdot_number).ilike(search_term)
        )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Client.created_at,
            "name": Client.name,
            "mc_number": Client.mc_number,
            "usdot_number": Client.usdot_number,
        },
        default_column=Client.created_at,
    )

    async def transform(items: list) -> list:
        return await _build_admin_carrier_read_bulk(db, items)

    log.info("admin_list_carriers", user_id=current_user.id, search=search)
    return await paginate(db, stmt, transformer=transform)


@router.get("/statistics", response_model=PlatformStatistics)
async def get_platform_statistics(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return aggregate platform-wide statistics (super_admin only).

    Queries:
    - Total carrier count
    - Total user count
    - Total active, non-archived drivers across all carriers
    - Total active, non-archived vehicles across all carriers
    """
    carriers_stmt = (
        select(func.count()).select_from(Client).where(Client.deleted_at.is_(None))
    )
    users_stmt = select(func.count()).select_from(User)
    active_drivers_stmt = (
        select(func.count())
        .select_from(Driver)
        .where(
            Driver.lifecycle_stage == LifecycleStage.active,
            Driver.archived_at.is_(None),
        )
    )
    active_vehicles_stmt = (
        select(func.count())
        .select_from(Vehicle)
        .where(
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
    )

    total_carriers = (await db.execute(carriers_stmt)).scalar_one()
    total_users = (await db.execute(users_stmt)).scalar_one()
    total_active_drivers = (await db.execute(active_drivers_stmt)).scalar_one()
    total_active_vehicles = (await db.execute(active_vehicles_stmt)).scalar_one()

    log.info("admin_platform_statistics", user_id=current_user.id)

    return PlatformStatistics(
        total_carriers=total_carriers,
        total_users=total_users,
        total_active_drivers=total_active_drivers,
        total_active_vehicles=total_active_vehicles,
    )
