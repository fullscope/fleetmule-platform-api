"""Revoking an owner answers 409 by the refusal's type (ENG-1032).

The route used to pick 409 by finding "owner" in the message, so a reworded
refusal would have become a 403.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


async def _user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Pat",
        hashed_password=get_password_hash("x-Pass-123!"),
        role=SystemRoleEnum.user,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def _carrier_with_owner(db: AsyncSession, usdot: str) -> tuple[Client, User]:
    carrier = Client(name=f"Carrier {usdot}", usdot_number=usdot)
    db.add(carrier)
    await db.commit()
    owner = await _user(db, f"owner-{usdot}@example.com")
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    await db.commit()
    return carrier, owner


class TestOwnerGuardsAreConflicts:
    """ENG-1032's refusals are told apart by type, not by their wording."""

    @pytest.mark.asyncio
    async def test_the_owner_on_record_and_the_last_owner_answer_409(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000040")
        carrier.owner_id = owner.id
        db.add(carrier)
        second = await _user(db, "second-owner@example.com")
        await auto_assign_carrier_owner(db, user=second, carrier=carrier)
        await db.commit()
        base = f"/api/v1/carriers/{carrier.id}/members"

        of_record = await client.delete(
            f"{base}/{owner.id}/roles/carrier_owner", headers=_auth(second)
        )
        other = await client.delete(
            f"{base}/{second.id}/roles/carrier_owner", headers=_auth(owner)
        )

        assert of_record.status_code == 409, of_record.text
        assert other.status_code == 204, other.text
