"""Admin delinquency router — super-admin panel endpoints for configuring the
global delinquency flow (Active → Grace → Warning → Restricted → Suspended).

Mounted at:
- ``GET /api/v1/admin/delinquency/steps``  — read the current flow
- ``PUT /api/v1/admin/delinquency/steps``  — save the flow (steps edited in place)

These endpoints require the ``super_admin`` system role and must NOT be exposed
to MCP sub-agents.  The advancement logic itself lives in fleetmule-core's
``delinquency_service`` (the single "clearance of logic").
"""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, status
from fleetmule_core.exceptions import ValidationError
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
    """Save the delinquency flow (super_admin only).

    The list is the whole flow in order; positions follow it.  Steps are edited
    in place: an entry carrying an ``id`` (or, without one, the name of an
    existing step) updates that step, so the accounts on it stay on it with
    their timers.  A step left out is deleted, and the accounts that were on it
    are placed again by balance straight away, without a notice.

    Answers 422 for a flow that would restrict accounts it should not: a first
    step that blocks, two steps with one name, or balance thresholds that do
    not go down from one step to the next.
    """
    try:
        steps = await delinquency_service.replace_flow(
            db, [step.model_dump() for step in body.steps]
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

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
