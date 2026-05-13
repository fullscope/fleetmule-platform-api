"""Admin carrier limits router — super-admin panel endpoints for managing
per-carrier usage limits.

Mounted at:
- ``GET /api/v1/admin/carriers/{carrier_id}/limits``  — read current limits
- ``PUT /api/v1/admin/carriers/{carrier_id}/limits``  — bulk-update limits

These endpoints bypass carrier membership checks and require ``super_admin``
system role.  They must NOT be exposed to MCP sub-agents.
"""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Path, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.services import audit_service
from fleetmule_core.services.usage.usage_service import get_or_create_limits

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.admin import CarrierUsageLimitRead, CarrierUsageLimitUpdate

log = structlog.get_logger()

router = APIRouter()


async def _get_carrier_or_404(db: AsyncSessionDep, carrier_id: int) -> Client:
    """Fetch a carrier by ID, raising 404 if not found."""
    carrier = await Client.find(db, carrier_id)
    if carrier is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Carrier not found",
        )
    return carrier


@router.get(
    "/carriers/{carrier_id}/limits",
    response_model=CarrierUsageLimitRead,
)
async def get_carrier_limits(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    carrier_id: int = Path(...),
) -> Any:
    """Return the carrier's configurable usage limits (super_admin only).

    Creates the limits row with default values if it does not yet exist.
    Bypasses carrier membership checks — super admins can read any carrier's
    limits without holding an explicit carrier role.
    """
    await _get_carrier_or_404(db, carrier_id)

    limits = await get_or_create_limits(db, carrier_id)

    log.info(
        "admin_carrier_limits_read",
        carrier_id=carrier_id,
        user_id=current_user.id,
    )

    return limits


@router.put(
    "/carriers/{carrier_id}/limits",
    response_model=CarrierUsageLimitRead,
)
async def update_carrier_limits(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: CarrierUsageLimitUpdate,
    carrier_id: int = Path(...),
) -> Any:
    """Bulk-update limit fields for a carrier (super_admin only).

    Only the fields explicitly included in the request body are updated;
    unset fields retain their current values.  Records an audit log entry
    after the update is persisted.
    """
    await _get_carrier_or_404(db, carrier_id)

    limits = await get_or_create_limits(db, carrier_id)

    updates = body.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(limits, field, value)

    await limits.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="carrier.limits.updated",
        target_type="carrier_usage_limit",
        target_id=limits.id,
        metadata=updates,
        client_id=carrier_id,
    )

    log.info(
        "admin_carrier_limits_updated",
        carrier_id=carrier_id,
        user_id=current_user.id,
        fields_updated=list(updates.keys()),
    )

    return limits
