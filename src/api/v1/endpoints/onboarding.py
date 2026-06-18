"""Carrier onboarding state endpoints.

Tracks which onboarding steps a carrier has completed or skipped.
Routes are carrier-scoped under /carriers/{client_id}/onboarding.
"""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    CarrierOnboardingState,
    OnboardingStep,
)
from sqlmodel import SQLModel, select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission

logger = structlog.get_logger()

router = APIRouter()

# ---------------------------------------------------------------------------
# Schemas (defined inline — small enough to not warrant a separate file)
# ---------------------------------------------------------------------------

_VALID_STEPS = {s.value for s in OnboardingStep}


class OnboardingStateRead(SQLModel):
    """Public representation of a carrier's onboarding state."""

    id: int | None = None
    client_id: int
    completed_steps: list[str]
    skipped_steps: list[str]
    current_step: str | None = None
    completed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    is_complete: bool = False
    remaining_steps: list[str] = []


class OnboardingStepRequest(SQLModel):
    """Body for complete-step and skip-step endpoints."""

    step: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_read(state: CarrierOnboardingState) -> OnboardingStateRead:
    """Convert a model instance into the response schema."""
    completed = set(state.completed_steps or [])
    skipped = set(state.skipped_steps or [])
    remaining = [
        s for s in ONBOARDING_STEP_ORDER if s not in completed and s not in skipped
    ]
    is_complete = state.completed_at is not None or len(remaining) == 0
    return OnboardingStateRead(
        id=state.id,
        client_id=state.client_id,
        completed_steps=list(state.completed_steps or []),
        skipped_steps=list(state.skipped_steps or []),
        current_step=state.current_step,
        completed_at=state.completed_at,
        created_at=state.created_at,
        updated_at=state.updated_at,
        is_complete=is_complete,
        remaining_steps=remaining,
    )


def _next_step(completed: set[str], skipped: set[str]) -> str | None:
    """Return the first step in the ordered sequence that is neither done nor skipped."""
    for s in ONBOARDING_STEP_ORDER:
        if s not in completed and s not in skipped:
            return s
    return None


async def _get_or_create_state(
    db: AsyncSessionDep,
    client_id: int,
) -> CarrierOnboardingState:
    """Fetch the onboarding state for a carrier, creating a new one if absent."""
    result = await db.execute(
        select(CarrierOnboardingState).where(
            CarrierOnboardingState.client_id == client_id
        )
    )
    state = result.scalar_one_or_none()
    if state is None:
        state = CarrierOnboardingState(
            client_id=client_id,
            completed_steps=[],
            skipped_steps=[],
            current_step=ONBOARDING_STEP_ORDER[0] if ONBOARDING_STEP_ORDER else None,
        )
        await state.save(db)
    return state


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=OnboardingStateRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
)
async def get_onboarding_state(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Get the onboarding state for the carrier, creating it if it does not exist."""
    state = await _get_or_create_state(db, client.id)
    return _build_read(state)


@router.post(
    "/complete-step",
    response_model=OnboardingStateRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
)
async def complete_onboarding_step(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: OnboardingStepRequest,
) -> Any:
    """Mark an onboarding step as completed.

    - Adds the step to ``completed_steps`` (idempotent — duplicate completes are no-ops).
    - Removes the step from ``skipped_steps`` if present.
    - Advances ``current_step`` to the next incomplete, non-skipped step.
    - Sets ``completed_at`` when all steps are either completed or skipped.
    """
    if body.step not in _VALID_STEPS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid step '{body.step}'. Valid steps: {sorted(_VALID_STEPS)}",
        )

    state = await _get_or_create_state(db, client.id)

    completed = set(state.completed_steps or [])
    skipped = set(state.skipped_steps or [])

    if body.step not in completed:
        completed.add(body.step)
    # Remove from skipped if previously skipped
    skipped.discard(body.step)

    state.completed_steps = list(completed)
    state.skipped_steps = list(skipped)
    state.current_step = _next_step(completed, skipped)

    # Mark fully complete when no steps remain
    all_done = all(s in completed or s in skipped for s in ONBOARDING_STEP_ORDER)
    if all_done and state.completed_at is None:
        state.completed_at = datetime.now(UTC)

    await state.save(db)

    logger.info(
        "onboarding_step_completed",
        carrier_id=client.id,
        user_id=current_user.id,
        step=body.step,
    )

    return _build_read(state)


@router.post(
    "/skip-step",
    response_model=OnboardingStateRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
)
async def skip_onboarding_step(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: OnboardingStepRequest,
) -> Any:
    """Mark an onboarding step as skipped.

    - Adds the step to ``skipped_steps`` (idempotent).
    - Does not remove from ``completed_steps`` (a step that is already complete
      cannot be un-completed by skipping it).
    - Advances ``current_step`` to the next eligible step.
    - Sets ``completed_at`` when all steps are either completed or skipped.
    """
    if body.step not in _VALID_STEPS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid step '{body.step}'. Valid steps: {sorted(_VALID_STEPS)}",
        )

    state = await _get_or_create_state(db, client.id)

    completed = set(state.completed_steps or [])
    skipped = set(state.skipped_steps or [])

    if body.step not in skipped:
        skipped.add(body.step)

    state.skipped_steps = list(skipped)
    state.current_step = _next_step(completed, skipped)

    # Mark fully complete when no steps remain
    all_done = all(s in completed or s in skipped for s in ONBOARDING_STEP_ORDER)
    if all_done and state.completed_at is None:
        state.completed_at = datetime.now(UTC)

    await state.save(db)

    logger.info(
        "onboarding_step_skipped",
        carrier_id=client.id,
        user_id=current_user.id,
        step=body.step,
    )

    return _build_read(state)
