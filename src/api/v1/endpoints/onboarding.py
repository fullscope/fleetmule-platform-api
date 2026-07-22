"""Carrier onboarding state endpoints.

Tracks which onboarding steps a carrier has completed or skipped.
Routes are carrier-scoped under /carriers/{client_id}/onboarding.
"""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    CarrierOnboardingState,
    OnboardingStep,
)
from fleetmule_core.models.subscription import SubscriptionStatus
from fleetmule_core.models.user import User
from fleetmule_core.services import audit_service
from fleetmule_core.services.billing import subscription_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission, resolve_carrier_billing_owner
from src.schemas.onboarding import OnboardingStateRead, OnboardingStepRequest
from src.settings import get_settings

logger = structlog.get_logger()

router = APIRouter()

# ---------------------------------------------------------------------------
# Valid step values derived from the core enum
# ---------------------------------------------------------------------------

_VALID_STEPS = {s.value for s in OnboardingStep}

# Subscription states that count as "the owner has a real, live subscription", so
# the ``select_plan`` onboarding step stays legitimately completed.  ``past_due``
# is included — that owner *did* subscribe; a failed renewal is the delinquency
# flow's concern, not onboarding's.  Every other state (``incomplete``,
# ``canceled``, ``unpaid``, ``pending_enterprise``, or no subscription row at
# all) means they never truly subscribed.
_SUBSCRIBED_STATUSES = {SubscriptionStatus.active, SubscriptionStatus.past_due}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _effective_step_order() -> list[OnboardingStep]:
    """Onboarding steps that actually apply given the current feature flags.

    The ``select_plan`` step drives the carrier-owner through the monthly
    subscription checkout, which 404s when ``APP_SUBSCRIPTION_ENABLED`` is off.
    Dropping it here keeps that step out of ``remaining``/``current_step`` and
    out of the "all done" check so onboarding can still complete when the
    subscription feature is disabled.
    """
    if get_settings().SUBSCRIPTION_ENABLED:
        return list(ONBOARDING_STEP_ORDER)
    return [s for s in ONBOARDING_STEP_ORDER if s != OnboardingStep.select_plan]


def _build_read(state: CarrierOnboardingState) -> OnboardingStateRead:
    """Convert a model instance into the response schema."""
    completed = set(state.completed_steps or [])
    skipped = set(state.skipped_steps or [])
    step_order = _effective_step_order()
    remaining = [s for s in step_order if s not in completed and s not in skipped]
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
    for s in _effective_step_order():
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


async def _reopen_select_plan_if_unsubscribed(
    db: AsyncSessionDep,
    current_user: User,
    carrier: Carrier,
    state: CarrierOnboardingState,
) -> None:
    """Self-heal a ``select_plan`` step that was completed without subscribing.

    A now-fixed onboarding UI bug let the "Choose plan" button mark
    ``select_plan`` complete directly — bypassing Checkout — so some carriers
    show the subscription step done while their owner never actually subscribed.
    On read, when this carrier's billing manager (its owner, or a delegated
    Admin + Billing Manager) is looking and the owner has no live subscription,
    drop the bogus completion so the step resurfaces.

    No-op unless subscriptions are enabled, ``select_plan`` is currently marked
    complete, the viewer can manage this carrier's billing, and the owner is
    outside any super-admin free-use window (during which the step is hidden by
    design).  Idempotent — once dropped, later reads short-circuit immediately.
    """
    # Only meaningful when select_plan actually applies and is marked complete.
    if OnboardingStep.select_plan not in _effective_step_order():
        return
    completed = set(state.completed_steps or [])
    if OnboardingStep.select_plan not in completed:
        return

    # The check runs only for this carrier's owner / delegated billing manager.
    owner = await resolve_carrier_billing_owner(db, current_user, carrier)
    if owner is None:
        return

    # Inside a free-use window the plan step is intentionally hidden — leave it.
    pricing = await subscription_service.get_custom_price(db, owner.id)
    if subscription_service.free_use_active(pricing):
        return

    # A live subscription keeps the step legitimately complete.
    sub = await subscription_service.get_subscription(db, owner.id)
    if sub is not None and sub.status in _SUBSCRIBED_STATUSES:
        return

    # Not subscribed → reopen the step and mark onboarding incomplete again.
    completed.discard(OnboardingStep.select_plan)
    skipped = set(state.skipped_steps or [])
    state.completed_steps = list(completed)
    state.current_step = _next_step(completed, skipped)
    state.completed_at = None
    await state.save(db)

    logger.info(
        "onboarding_select_plan_reopened",
        carrier_id=carrier.id,
        owner_id=owner.id,
        user_id=current_user.id,
        subscription_status=str(sub.status) if sub is not None else None,
    )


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
    # Reconcile a subscription step left completed by a since-fixed UI bug: if the
    # owner isn't actually subscribed, reopen it so they're prompted to subscribe.
    await _reopen_select_plan_if_unsubscribed(db, current_user, client, state)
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
    try:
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
        all_done = all(s in completed or s in skipped for s in _effective_step_order())
        if all_done and state.completed_at is None:
            state.completed_at = datetime.now(UTC)

        await state.save(db)

        logger.info(
            "onboarding_step_completed",
            carrier_id=client.id,
            user_id=current_user.id,
            step=body.step,
        )

        await audit_service.record(
            db,
            actor=current_user,
            action="onboarding_step.completed",
            target_type="onboarding_step",
            target_id=body.step,
            client_id=client.id,
            metadata={"step": body.step},
        )
        # Suppress the audit middleware's generic fallback — we wrote the entry above.
        structlog.contextvars.bind_contextvars(_audit_recorded=True)

        return _build_read(state)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "complete_onboarding_step_failed",
            carrier_id=client.id,
            step=body.step,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to complete onboarding step: {exc}",
        ) from exc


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
    try:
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
        all_done = all(s in completed or s in skipped for s in _effective_step_order())
        if all_done and state.completed_at is None:
            state.completed_at = datetime.now(UTC)

        await state.save(db)

        logger.info(
            "onboarding_step_skipped",
            carrier_id=client.id,
            user_id=current_user.id,
            step=body.step,
        )

        await audit_service.record(
            db,
            actor=current_user,
            action="onboarding_step.skipped",
            target_type="onboarding_step",
            target_id=body.step,
            client_id=client.id,
            metadata={"step": body.step},
        )
        # Suppress the audit middleware's generic fallback — we wrote the entry above.
        structlog.contextvars.bind_contextvars(_audit_recorded=True)

        return _build_read(state)
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "skip_onboarding_step_failed",
            carrier_id=client.id,
            step=body.step,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to skip onboarding step: {exc}",
        ) from exc
