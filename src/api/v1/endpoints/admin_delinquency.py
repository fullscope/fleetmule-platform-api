"""Admin delinquency router — super-admin panel endpoints for configuring the
global delinquency flow (Active → Grace → Warning → Restricted → Suspended).

Mounted at:
- ``GET /api/v1/admin/delinquency/steps``  — read the current flow
- ``PUT /api/v1/admin/delinquency/steps``  — bulk-replace the flow

These endpoints require the ``super_admin`` system role and must NOT be exposed
to MCP sub-agents.  The advancement logic itself lives in fleetmule-core's
``delinquency_service`` (the single "clearance of logic").
"""

from typing import Any

import structlog
from fastapi import APIRouter
from fleetmule_core.services import audit_service
from fleetmule_core.services.billing import delinquency_service

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.admin import DelinquencyFlowUpdate, DelinquencyStepRead

log = structlog.get_logger()

router = APIRouter()


@router.get(
    "/delinquency/steps",
    response_model=list[DelinquencyStepRead],
)
async def get_delinquency_flow(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return the global delinquency flow, seeding defaults on first read."""
    steps = await delinquency_service.get_or_seed_flow(db)
    log.info("admin_delinquency_flow_read", user_id=current_user.id)
    return steps


@router.put(
    "/delinquency/steps",
    response_model=list[DelinquencyStepRead],
)
async def update_delinquency_flow(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: DelinquencyFlowUpdate,
) -> Any:
    """Replace the entire delinquency flow (super_admin only).

    The submitted steps fully replace the existing flow; positions are assigned
    from list order.  Accounts pointing at removed steps fall back to Active and
    are re-resolved on the next evaluation.
    """
    steps = await delinquency_service.replace_flow(
        db, [step.model_dump() for step in body.steps]
    )

    await audit_service.record(
        db,
        actor=current_user,
        action="delinquency.flow.updated",
        target_type="delinquency_flow",
        metadata={"step_count": len(steps), "names": [s.name for s in steps]},
    )

    log.info(
        "admin_delinquency_flow_updated",
        user_id=current_user.id,
        step_count=len(steps),
    )
    return steps
