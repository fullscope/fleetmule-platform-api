"""Carrier-scoped billing actions available to ordinary carrier members.

Distinct from :mod:`src.api.v1.endpoints.billing` (the owner-only, global
``/users/me/billing`` surface): these routes hang under
``/carriers/{client_id}/billing`` so a non-owner member can act on the carrier's
shared prepaid balance — namely nudge the billing owner to add funds after a
screening pushed the balance negative.
"""

from fastapi import APIRouter, Depends

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.billing import NotifyOwnerResult
from src.services import billing_service

router = APIRouter()


@router.post(
    "/notify-owner",
    response_model=NotifyOwnerResult,
    dependencies=[Depends(require_carrier_permission("hiring.manage"))],
)
async def notify_owner_low_balance(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> NotifyOwnerResult:
    """Ask the carrier's billing owner(s) to add funds.

    Backs the "Notify owner" button shown to non-owner members after a screening
    pushed the carrier's prepaid balance negative.  The email is throttled to one
    per owner per day, and owners who have since topped up are skipped, so the
    request is safe to retry.
    """
    notified = await billing_service.notify_billing_owner_low_balance(
        db, carrier_id=client.id, requested_by=current_user
    )
    return NotifyOwnerResult(notified=notified)
