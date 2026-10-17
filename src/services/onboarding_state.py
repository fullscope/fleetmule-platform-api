"""Shared read of a carrier's onboarding row for every writer of its step lists.

The onboarding endpoints and the Stripe webhook each read ``completed_steps`` /
``skipped_steps``, change them and write them back. They all go through
``get_or_create_state(..., lock=True)`` so the read holds the row until the
caller's transaction ends; a writer that reads without the lock can write back
a list that is missing a step another request has since recorded (ENG-1033).
"""

from __future__ import annotations

from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    CarrierOnboardingState,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession


async def find_state(
    db: AsyncSession, client_id: int, *, lock: bool
) -> CarrierOnboardingState | None:
    stmt = select(CarrierOnboardingState).where(
        CarrierOnboardingState.client_id == client_id
    )
    if lock:
        # populate_existing: a row already in the session would otherwise be
        # handed back as it was read, before whoever held the lock wrote to it.
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    return (await db.execute(stmt)).scalar_one_or_none()


async def get_or_create_state(
    db: AsyncSession,
    client_id: int,
    *,
    lock: bool = False,
) -> CarrierOnboardingState:
    """Fetch the onboarding state for a carrier, creating a new one if absent.

    Flushes and never commits: the caller's commit makes it real. Two first
    reads at once both find no row; the second insert collides on
    ``client_id`` and re-reads the row the first wrote rather than failing
    (ENG-1033). ``lock`` holds the row until the caller's transaction ends, for
    a write that reads the step lists and writes them back — without it a step
    written by a concurrent request is lost.
    """
    state = await find_state(db, client_id, lock=lock)
    if state is not None:
        return state
    try:
        async with db.begin_nested():
            state = CarrierOnboardingState(
                client_id=client_id,
                completed_steps=[],
                skipped_steps=[],
                current_step=ONBOARDING_STEP_ORDER[0]
                if ONBOARDING_STEP_ORDER
                else None,
            )
            db.add(state)
    except IntegrityError:
        state = await find_state(db, client_id, lock=lock)
        if state is None:
            raise
    return state
