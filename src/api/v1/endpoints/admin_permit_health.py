"""Admin read endpoints for permit-portal synthetic health checks (R2).

Surfaces ``PermitPortalHealthCheck`` rows written by
``src/workers/tasks/permit_health.py`` — the scheduled job that exercises
each live state permit portal read-only every 6 hours. This is an
engineering/ops surface, not a carrier-facing or agent-facing one: no route
here carries an ``agent:*`` tag, so none of it is exposed via MCP.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from fleetmule_core.integrations.permits.registry import (
    PORTAL_REGISTRY,
    PortalCapability,
)
from fleetmule_core.models.permit_health import PermitPortalHealthCheck
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.deps.rbac import require_system_permission
from src.schemas.permit_health import (
    PermitHealthCheckRead,
    PermitHealthHistoryResponse,
    PermitHealthLatestEntry,
    PermitHealthLatestResponse,
)

router = APIRouter(
    dependencies=[Depends(require_system_permission("system.permits.health.read"))]
)


def _live_portals() -> list[str]:
    """Portal keys with AUTHENTICATE capability — same set the health-check
    orchestrator checks against, so this surface never shows a portal the
    scheduler would never touch (and never hides one it does)."""
    return [
        pt.value
        for pt, info in PORTAL_REGISTRY.items()
        if PortalCapability.AUTHENTICATE in info.capabilities
    ]


def _to_read(row: PermitPortalHealthCheck) -> PermitHealthCheckRead:
    return PermitHealthCheckRead(
        id=row.id,
        portal=str(row.portal),
        status=row.status,
        checks=row.checks or {},
        failure_summary=row.failure_summary,
        duration_ms=row.duration_ms,
        carrier_id=row.carrier_id,
        checked_at=row.checked_at,
    )


@router.get("/permit-health", response_model=PermitHealthLatestResponse)
async def get_permit_health_latest(db: AsyncSessionDep) -> Any:
    """Latest health-check row per live portal, plus each portal's last-ok time.

    A portal with no rows at all (never checked, or pruned past 90 days) still
    appears with ``latest: null`` / ``last_ok_at: null`` — that absence is
    itself signal (the staleness alarm in ticket 8 watches for exactly this).
    """
    items: list[PermitHealthLatestEntry] = []
    for portal in _live_portals():
        latest_stmt = (
            select(PermitPortalHealthCheck)
            .where(PermitPortalHealthCheck.portal == portal)
            .order_by(PermitPortalHealthCheck.checked_at.desc())
            .limit(1)
        )
        latest_row = (await db.execute(latest_stmt)).scalars().first()

        last_ok_stmt = (
            select(PermitPortalHealthCheck.checked_at)
            .where(
                PermitPortalHealthCheck.portal == portal,
                PermitPortalHealthCheck.status == "ok",
            )
            .order_by(PermitPortalHealthCheck.checked_at.desc())
            .limit(1)
        )
        last_ok_at = (await db.execute(last_ok_stmt)).scalars().first()

        items.append(
            PermitHealthLatestEntry(
                portal=portal,
                latest=_to_read(latest_row) if latest_row else None,
                last_ok_at=last_ok_at,
            )
        )

    return PermitHealthLatestResponse(items=items)


@router.get("/permit-health/{portal}", response_model=PermitHealthHistoryResponse)
async def get_permit_health_history(
    portal: str,
    db: AsyncSessionDep,
    limit: int = Query(default=50, ge=1, le=500),
) -> Any:
    """Recent history for one portal, most recent first."""
    stmt = (
        select(PermitPortalHealthCheck)
        .where(PermitPortalHealthCheck.portal == portal)
        .order_by(PermitPortalHealthCheck.checked_at.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).scalars().all()
    return PermitHealthHistoryResponse(portal=portal, items=[_to_read(r) for r in rows])
