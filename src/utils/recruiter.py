"""Helpers for assigning a carrier-team member as a driver/candidate's recruiter."""

from fastapi import HTTPException
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.utils.service_accounts import not_service_account


async def resolve_recruiter_assignment(
    db: AsyncSession, carrier_id: int, data: dict
) -> None:
    """Validate ``recruiter_user_id`` (when present) and denormalize the
    user's name into ``recruiter_assigned``.

    Mutates *data* in place:
    - When ``recruiter_user_id`` is set, looks up the user, verifies they are
      a member of *carrier_id*, and writes the resolved full name into
      ``recruiter_assigned``.
    - When ``recruiter_user_id`` is explicitly ``None``, clears
      ``recruiter_assigned`` too so the two fields stay in sync.
    - When ``recruiter_user_id`` is not in *data* at all, leaves both fields
      untouched (caller is doing a partial update that doesn't touch the
      recruiter assignment).

    Raises 400 if the referenced user is not a member of *carrier_id*.
    """
    if "recruiter_user_id" not in data:
        return

    rid = data["recruiter_user_id"]
    if rid is None:
        data["recruiter_assigned"] = None
        return

    # A service account holds a carrier role, so "is a member" alone admits
    # Molly as somebody's recruiter — by id, although no picker offers her.
    result = await db.exec(
        select(User)
        .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
        .where(
            User.id == rid,
            UserCarrierRole.carrier_id == carrier_id,
            not_service_account(),
        )
        .limit(1)
    )
    member = result.first()
    if member is None:
        raise HTTPException(
            status_code=400,
            detail="recruiter_user_id is not a member of this carrier",
        )

    full_name = (
        " ".join(filter(None, [member.first_name, member.last_name])) or member.email
    )
    data["recruiter_assigned"] = full_name
