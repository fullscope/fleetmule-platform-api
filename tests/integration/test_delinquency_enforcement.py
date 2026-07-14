"""Delinquency enforcement is carrier-scoped, never member-scoped.

An owner's delinquency/suspension locks the carrier(s) that owner *funds* and
nothing else:

* the paid-screening guard (``ensure_can_charge``) blocks only the carrier being
  charged — resolved from that carrier's own billing owner;
* ``GET /users/me`` reports delinquency **per carrier** (each carrier reflects
  its own owner's account) and leaves the caller's own account status untouched,
  so a member of a suspended carrier is never marked delinquent/suspended and
  stays fully normal on their other carriers.
"""

import pytest
from fastapi import HTTPException
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.billing import delinquency_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, *, usdot: str, owner_id: int) -> Client:
    carrier = Client(name=f"Carrier {usdot}", usdot_number=usdot, owner_id=owner_id)
    await carrier.save(db)
    return carrier


async def _park_owner_at_step(
    db: AsyncSession, owner_id: int, step_name: str
) -> UserBillingAccount:
    """Give *owner_id* a billing account parked at the named delinquency step."""
    steps = await delinquency_service.get_or_seed_flow(db)
    step = next(s for s in steps if s.name == step_name)
    balance = 0 if step_name == "Active" else -100_000
    account = UserBillingAccount(
        user_id=owner_id,
        balance_cents=balance,
        delinquency_step_id=step.id,
    )
    await account.save(db)
    return account


async def _add_member(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add *user* as a non-owner member of *carrier* (holds no billing account)."""
    role = CarrierRole(name="recruiter")
    db.add(role)
    await db.flush()
    db.add(
        UserCarrierRole(
            user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
        )
    )
    await db.commit()


# ---------------------------------------------------------------------------
# ensure_can_charge — the paid-screening guard
# ---------------------------------------------------------------------------


class TestEnsureCanChargeIsCarrierScoped:
    @pytest.mark.asyncio
    async def test_suspended_owner_blocks_only_their_carrier(
        self, db: AsyncSession
    ):
        from src.api.v1.endpoints.candidates import ensure_can_charge

        owner_bad = await _make_user(db, "owner-bad@example.com")
        owner_good = await _make_user(db, "owner-good@example.com")
        carrier_bad = await _make_carrier(db, usdot="1001", owner_id=owner_bad.id)
        carrier_good = await _make_carrier(db, usdot="1002", owner_id=owner_good.id)
        await _park_owner_at_step(db, owner_bad.id, "Suspended")
        await _park_owner_at_step(db, owner_good.id, "Active")

        # The suspended owner's carrier is charge-blocked (402).
        with pytest.raises(HTTPException) as exc:
            await ensure_can_charge(db, carrier_bad.id)
        assert exc.value.status_code == 402

        # The good-standing owner's carrier is unaffected — no raise.
        await ensure_can_charge(db, carrier_good.id)

    @pytest.mark.asyncio
    async def test_carrier_without_owner_is_fail_open(self, db: AsyncSession):
        from src.api.v1.endpoints.candidates import ensure_can_charge

        # No such carrier / no resolvable owner ⇒ charge allowed.
        await ensure_can_charge(db, 987_654)


# ---------------------------------------------------------------------------
# GET /users/me — per-carrier status, member account never changes
# ---------------------------------------------------------------------------


class TestMeDelinquencyIsPerCarrier:
    @pytest.mark.asyncio
    async def test_member_of_suspended_carrier_unchanged_on_other_carriers(
        self, client: AsyncClient, db: AsyncSession
    ):
        owner_bad = await _make_user(db, "me-owner-bad@example.com")
        owner_good = await _make_user(db, "me-owner-good@example.com")
        carrier_bad = await _make_carrier(db, usdot="2001", owner_id=owner_bad.id)
        carrier_good = await _make_carrier(db, usdot="2002", owner_id=owner_good.id)
        await _park_owner_at_step(db, owner_bad.id, "Suspended")
        await _park_owner_at_step(db, owner_good.id, "Active")

        # A member of BOTH carriers who owns neither (no billing account).
        member = await _make_user(db, "me-member@example.com")
        await _add_member(db, member, carrier_bad)
        await _add_member(db, member, carrier_good)

        token = create_access_token(subject=member.id)
        resp = await client.get(
            "/api/v1/users/me", headers={"Authorization": f"Bearer {token}"}
        )
        assert resp.status_code == 200
        data = resp.json()

        carriers = {c["carrier_id"]: c for c in data["carriers"]}

        # The suspended owner's carrier is locked for the member...
        bad = carriers[carrier_bad.id]["delinquency"]
        assert bad["step"] == "Suspended"
        assert bad["blocks_charges"] is True
        assert bad["blocks_platform"] is True

        # ...while the good-standing carrier stays fully normal.
        good = carriers[carrier_good.id]["delinquency"]
        assert good["step"] == "Active"
        assert good["blocks_charges"] is False
        assert good["blocks_platform"] is False

        # The member's OWN account status is unchanged — never delinquent /
        # suspended just because a carrier they belong to is.
        assert data["delinquency"]["step"] == "Active"
        assert data["delinquency"]["blocks_charges"] is False
        assert data["delinquency"]["blocks_platform"] is False
