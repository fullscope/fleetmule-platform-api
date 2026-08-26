"""User-scoped "Meet Molly" setup wizard endpoints.

Named ``user_onboarding`` (not ``onboarding``) to avoid a module import
collision with the carrier-scoped ``onboarding`` router already registered
in ``src/api/v1/api.py``. Auth is ``CurrentUser`` only — no carrier
permission, no ``client_id`` — and the router carries no ``agent:*`` tag so
it stays off the MCP tool surface, matching the other ``/users/me`` routers.
"""

import structlog
from fastapi import APIRouter, HTTPException, status
from fleetmule_core.models.user import User
from fleetmule_core.models.user_onboarding import (
    USER_ONBOARDING_STEP_ORDER,
    UserOnboardingState,
    UserOnboardingStep,
)
from fleetmule_core.services import user_onboarding_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.user_onboarding import (
    UserOnboardingStateRead,
    UserOnboardingStepRequest,
)

logger = structlog.get_logger(__name__)

router = APIRouter()

_VALID_STEPS = {s.value for s in UserOnboardingStep}


def _validate_step(step: str) -> str:
    if step not in _VALID_STEPS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unknown onboarding step '{step}'. Must be one of: "
            f"{', '.join(USER_ONBOARDING_STEP_ORDER)}",
        )
    return step


async def _to_read(
    db: AsyncSession, current_user: User, state: UserOnboardingState
) -> UserOnboardingStateRead:
    """Build the response schema, recomputing derived fields fresh."""
    remaining_steps = [
        s
        for s in USER_ONBOARDING_STEP_ORDER
        if s not in state.completed_steps and s not in state.skipped_steps
    ]
    calendar_connected = await user_onboarding_service.is_calendar_connected(
        db, current_user.id
    )
    return UserOnboardingStateRead(
        id=state.id,
        user_id=state.user_id,
        completed_steps=state.completed_steps,
        skipped_steps=state.skipped_steps,
        current_step=state.current_step,
        dismissed_at=state.dismissed_at,
        completed_at=state.completed_at,
        created_at=state.created_at,
        updated_at=state.updated_at,
        is_complete=state.completed_at is not None or not remaining_steps,
        remaining_steps=remaining_steps,
        telegram_connected=user_onboarding_service.is_telegram_connected(current_user),
        calendar_connected=calendar_connected,
    )


@router.get("", response_model=UserOnboardingStateRead)
async def get_onboarding_state(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> UserOnboardingStateRead:
    """The current user's "Meet Molly" setup wizard state (auto-creates it)."""
    state = await user_onboarding_service.get_or_create(db, current_user.id)
    await db.commit()
    return await _to_read(db, current_user, state)


@router.post("/complete-step", response_model=UserOnboardingStateRead)
async def complete_onboarding_step(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: UserOnboardingStepRequest,
) -> UserOnboardingStateRead:
    """Mark a step completed (idempotent)."""
    step = _validate_step(body.step)
    state = await user_onboarding_service.complete_step(db, current_user.id, step)
    await db.commit()
    return await _to_read(db, current_user, state)


@router.post("/skip-step", response_model=UserOnboardingStateRead)
async def skip_onboarding_step(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: UserOnboardingStepRequest,
) -> UserOnboardingStateRead:
    """Mark a step skipped (idempotent, never un-completes a completed step)."""
    step = _validate_step(body.step)
    state = await user_onboarding_service.skip_step(db, current_user.id, step)
    await db.commit()
    return await _to_read(db, current_user, state)


@router.post("/dismiss", response_model=UserOnboardingStateRead)
async def dismiss_onboarding(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> UserOnboardingStateRead:
    """Record "Finish later" — sets dismissed_at only."""
    state = await user_onboarding_service.dismiss(db, current_user.id)
    await db.commit()
    return await _to_read(db, current_user, state)
