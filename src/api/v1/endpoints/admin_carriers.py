"""Admin carriers router — super-admin panel endpoints.

Mounted at:
- ``/api/v1/admin/carriers`` — list all carriers with search, sort, pagination
- ``/api/v1/admin/carriers/{carrier_id}/members`` — list carrier members (bypasses membership checks)
- ``/api/v1/admin/statistics``  — aggregate platform statistics

These endpoints bypass carrier membership checks and require ``super_admin``
system role.  They must NOT be exposed to MCP sub-agents.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from fleetmule_core.db.utils import escape_ilike
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import (
    CarrierLifecycleStatus,
    carrier_status,
    carrier_status_clause,
)
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
)
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import list_carrier_members
from fleetmule_core.services import audit_service
from fleetmule_core.services.compliance_service import (
    system_automations_pausable,
)
from sqlalchemy import distinct, func
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import col, select

from src.api.deps import AsyncSessionDep, CurrentUser, SuperAdminUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import not_service_account, require_system_permission
from src.schemas.admin import (
    CarrierAutomationPolicyRead,
    CarrierAutomationPolicyUpdate,
    PlatformStatistics,
)
from src.schemas.carrier import AdminCarrierRead, CarrierMemberRead
from src.services.system_automations import seed_system_automations
from src.utils.telegram_link import telegram_link_fields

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
            Driver.status == DriverStatus.active,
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
        .join(User, User.id == UserCarrierRole.user_id)
        .where(col(UserCarrierRole.carrier_id).in_(carrier_ids), not_service_account())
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
            system_automations_pausable=system_automations_pausable(c),
            status=carrier_status(c),
        )
        for c in carriers
    ]


async def _get_carrier_or_404(db: AsyncSessionDep, carrier_id: int) -> Client:
    """Fetch a carrier by ID, raising 404 if not found."""
    carrier = await Client.find(db, carrier_id)
    if carrier is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Carrier not found",
        )
    return carrier


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/carriers", response_model=FleetPage[AdminCarrierRead])
async def list_all_carriers(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    sort: SortParams = Depends(),
    search: str | None = Query(None, max_length=200),
    lifecycle: CarrierLifecycleStatus = Query(
        CarrierLifecycleStatus.active, alias="status"
    ),
) -> Any:
    """List all carriers on the platform (super_admin only).

    Unlike the regular ``/carriers`` endpoint, this does NOT filter by
    carrier membership — super admins can see every carrier.
    Supports full-text search on name and USDOT number, and ``status``
    (``active`` by default, ``archived`` or ``deleted``).
    """
    stmt = select(Client).where(carrier_status_clause(lifecycle))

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

    log.info(
        "admin_list_carriers",
        user_id=current_user.id,
        search=search,
        status=lifecycle.value,
    )
    return await paginate(db, stmt, transformer=transform)


@router.get(
    "/carriers/{carrier_id}/members",
    response_model=list[CarrierMemberRead],
)
async def admin_list_carrier_members(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    carrier_id: int = Path(...),
) -> Any:
    """List all members of any carrier with their roles (super_admin only).

    Bypasses carrier membership checks — super admins can view any carrier's
    members without holding an explicit carrier role.
    """
    carrier = await _get_carrier_or_404(db, carrier_id)
    members = await list_carrier_members(db, carrier.id)

    log.info(
        "admin_list_carrier_members",
        carrier_id=carrier.id,
        user_id=current_user.id,
    )

    return [
        CarrierMemberRead(
            user_id=u.id,
            email=u.email,
            first_name=u.first_name,
            last_name=u.last_name,
            roles=[r.name for r in roles],
            **telegram_link_fields(u),
        )
        for u, roles in members
    ]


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
            Driver.status == DriverStatus.active,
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


@router.patch(
    "/carriers/{carrier_id}/automation-policy",
    response_model=CarrierAutomationPolicyRead,
    dependencies=[
        Depends(require_system_permission("system.carriers.manage_automation_policy"))
    ],
)
async def update_carrier_automation_policy(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    data: CarrierAutomationPolicyUpdate,
    carrier_id: int = Path(...),
) -> Any:
    """Set whether a carrier is exempt from mandatory system automations.

    When ``system_automations_pausable`` is ``True``, the carrier's FMCSA
    Auto-Sync and Document Analysis system automations may be paused by its
    users (the compliance scan is never pausable, regardless of this flag).
    When set back to ``False``, any paused system automations for the
    carrier are immediately force-resumed.
    """
    carrier = await _get_carrier_or_404(db, carrier_id)
    if carrier.deleted_at is not None:
        # A soft-deleted carrier must not be force-activated back into
        # having live system automations by this endpoint.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Carrier not found",
        )

    settings = dict(carrier.settings or {})
    settings["system_automations_pausable"] = data.system_automations_pausable
    carrier.settings = settings
    flag_modified(carrier, "settings")
    db.add(carrier)

    await seed_system_automations(
        db, carrier.id, pausable=data.system_automations_pausable
    )

    # audit_service.record() commits internally — this is the single commit
    # point that atomically persists the settings change, the
    # seed_system_automations row changes, and the audit entry together
    # (previously carrier.save(db) committed the settings change on its own,
    # ahead of the automation-row changes and the final db.commit()).
    await audit_service.record(
        db,
        actor=current_user,
        action="admin.carrier.automation_policy_updated",
        target_type="carrier",
        target_id=carrier.id,
        metadata={"system_automations_pausable": data.system_automations_pausable},
        client_id=carrier.id,
    )

    log.info(
        "admin_carrier_automation_policy_updated",
        carrier_id=carrier.id,
        user_id=current_user.id,
        system_automations_pausable=data.system_automations_pausable,
    )

    return CarrierAutomationPolicyRead(
        carrier_id=carrier.id,
        system_automations_pausable=data.system_automations_pausable,
    )
