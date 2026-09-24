"""Admin stats router — super-admin panel endpoints for the users<->carriers
hierarchy and a slim carrier-activity list.

Mounted at:
- ``GET /api/v1/admin/stats/hierarchy``        — full users/carriers/memberships graph
- ``GET /api/v1/admin/stats/carrier-activity`` — slim carrier list (no balances)

Both endpoints are ``super_admin``-only (balance data is billing-sensitive)
and must NOT be exposed to MCP sub-agents — the router carries no ``agent:*``
tag, so the ``TagFilter`` prefix allowlist hides it automatically (precedent:
``admin_delinquency``).
"""

from typing import Any

import structlog
from fastapi import APIRouter, Query
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import (
    CarrierLifecycleStatus,
    carrier_status,
    carrier_status_clause,
)
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
)
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy import distinct, func, or_
from sqlmodel import col, select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.deps.rbac import not_service_account
from src.schemas.admin_stats import (
    AdminHierarchyResponse,
    CarrierActivityItem,
    CarrierActivityResponse,
    HierarchyCarrier,
    HierarchyMembership,
    HierarchyUser,
)

log = structlog.get_logger()

router = APIRouter()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _activity_counts(
    db: AsyncSessionDep,
    carrier_ids: list[int],
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Bulk active-driver / active-vehicle / distinct-member counts.

    Mirrors the 3 GROUP BY queries in
    ``admin_carriers.py::_build_admin_carrier_read_bulk`` (kept as a separate
    module-level helper here so both admin_stats endpoints can share it
    without duplicating the count SQL; ``admin_carriers`` behavior is
    unchanged).
    """
    if not carrier_ids:
        return {}, {}, {}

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
    return driver_counts, vehicle_counts, member_counts


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/stats/hierarchy", response_model=AdminHierarchyResponse)
async def get_admin_hierarchy(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    lifecycle: list[CarrierLifecycleStatus] | None = Query(None, alias="status"),
) -> Any:
    """Return the full users<->carriers hierarchy (super_admin only).

    Bulk queries only — no N+1. Only carriers whose status is in ``status``
    (repeatable; ``active`` when omitted) are returned, and membership edges
    are scoped to that carrier set. Users are returned whether active or not,
    so an archived carrier still lists the members its archive deactivated.
    Balances come from ``UserBillingAccount`` and are mapped to users directly
    and to carriers via ``owner_id``.
    """
    statuses = lifecycle or [CarrierLifecycleStatus.active]
    # Service accounts are left out here as in the member counts below, so a
    # carrier's member count equals the membership edges it is listed with.
    users = (
        (await db.execute(select(User).where(not_service_account()))).scalars().all()
    )

    carriers = (
        (
            await db.execute(
                select(Client).where(
                    or_(*(carrier_status_clause(st) for st in set(statuses)))
                )
            )
        )
        .scalars()
        .all()
    )
    carrier_ids = [c.id for c in carriers]

    role_rows = (
        await db.execute(
            select(
                UserCarrierRole.user_id,
                UserCarrierRole.carrier_id,
                CarrierRole.name,
            )
            .join(CarrierRole, UserCarrierRole.carrier_role_id == CarrierRole.id)
            .join(User, User.id == UserCarrierRole.user_id)
            # Scope membership edges to the carrier set returned above —
            # otherwise a membership row for a filtered-out carrier would leak
            # in even though the carrier itself is excluded.
            .where(
                col(UserCarrierRole.carrier_id).in_(carrier_ids),
                not_service_account(),
            )
        )
    ).all()

    role_map: dict[tuple[int, int], list[str]] = {}
    for user_id, carrier_id, role_name in role_rows:
        role_map.setdefault((user_id, carrier_id), []).append(role_name)

    memberships = [
        HierarchyMembership(user_id=uid, carrier_id=cid, roles=roles)
        for (uid, cid), roles in role_map.items()
    ]

    driver_counts, vehicle_counts, member_counts = await _activity_counts(
        db, carrier_ids
    )

    balance_rows = (
        await db.execute(
            select(UserBillingAccount.user_id, UserBillingAccount.balance_cents)
        )
    ).all()
    balances: dict[int, int] = {row[0]: row[1] for row in balance_rows}

    hierarchy_users = [
        HierarchyUser(
            id=u.id,
            email=u.email,
            first_name=u.first_name,
            last_name=u.last_name,
            role=u.role.value if u.role else None,
            is_active=u.is_active,
            last_active_at=u.last_active_at,
            created_at=u.created_at,
            has_google_login=u.google_id is not None,
            balance_cents=balances.get(u.id),
        )
        for u in users
    ]

    hierarchy_carriers = [
        HierarchyCarrier(
            id=c.id,
            name=c.name,
            usdot_number=c.usdot_number,
            mc_number=c.mc_number,
            authority_status=c.authority_status,
            owner_id=c.owner_id,
            active_driver_count=driver_counts.get(c.id, 0),
            active_vehicle_count=vehicle_counts.get(c.id, 0),
            member_count=member_counts.get(c.id, 0),
            owner_balance_cents=balances.get(c.owner_id) if c.owner_id else None,
            created_at=c.created_at,
            status=carrier_status(c),
        )
        for c in carriers
    ]

    log.info(
        "admin_hierarchy_read",
        user_id=current_user.id,
        user_count=len(hierarchy_users),
        carrier_count=len(hierarchy_carriers),
        membership_count=len(memberships),
    )

    return AdminHierarchyResponse(
        users=hierarchy_users,
        carriers=hierarchy_carriers,
        memberships=memberships,
    )


@router.get("/stats/carrier-activity", response_model=CarrierActivityResponse)
async def get_carrier_activity(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return a slim, non-paginated carrier-activity list (super_admin only).

    No balances. Defensively capped at 1000 carriers.
    """
    carriers = (
        (
            await db.execute(
                select(Client).where(Client.deleted_at.is_(None)).limit(1000)
            )
        )
        .scalars()
        .all()
    )
    carrier_ids = [c.id for c in carriers]

    driver_counts, vehicle_counts, member_counts = await _activity_counts(
        db, carrier_ids
    )

    items = [
        CarrierActivityItem(
            id=c.id,
            name=c.name,
            usdot_number=c.usdot_number,
            authority_status=c.authority_status,
            active_driver_count=driver_counts.get(c.id, 0),
            active_vehicle_count=vehicle_counts.get(c.id, 0),
            member_count=member_counts.get(c.id, 0),
        )
        for c in carriers
    ]

    log.info("admin_carrier_activity_read", user_id=current_user.id, count=len(items))

    return CarrierActivityResponse(carriers=items)
