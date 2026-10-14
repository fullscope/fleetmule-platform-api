"""An admin can't deactivate or delete the owner of a live carrier (ENG-1144).

The last-owner guard lived only in role revocation, so the admin user routes
could leave a carrier with an owner who can no longer sign in. Each of them now
refuses the owner on record of a live carrier, and leaves everyone else alone.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select

from tests.conftest import give_carrier_access


async def _user(db, email: str) -> User:
    user = User(
        email=email,
        first_name="Olive",
        last_name="Owner",
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _carrier(db, name: str, dot: str, *, archived: bool = False) -> Client:
    carrier = Client(name=name, usdot_number=dot, driver_count=1, vehicle_count=1)
    if archived:
        now = datetime.now(UTC)
        carrier.archived_at = now
        carrier.deleted_at = now
    await carrier.save(db)
    return carrier


async def _owner_of(db, email: str, *carriers: Client) -> User:
    user = await _user(db, email)
    for carrier in carriers:
        await give_carrier_access(db, user, carrier)
    return user


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class TestOwnerIsRefused:
    @pytest.mark.asyncio
    async def test_deactivating_the_owner_is_refused(
        self, db, client: AsyncClient, admin_token: str
    ):
        first = await _carrier(db, "Alpha Freight", "5510001")
        second = await _carrier(db, "Beta Haul", "5510002")
        owner = await _owner_of(db, "owner-patch@example.com", first, second)

        response = await client.patch(
            f"/api/v1/admin/users/{owner.id}",
            json={"is_active": False},
            headers=_auth(admin_token),
        )

        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert "Alpha Freight" in detail and "Beta Haul" in detail
        await db.refresh(owner)
        assert owner.is_active is True

    @pytest.mark.asyncio
    async def test_deleting_the_owner_is_refused(
        self, db, client: AsyncClient, admin_token: str
    ):
        carrier = await _carrier(db, "Gamma Lines", "5510003")
        owner = await _owner_of(db, "owner-delete@example.com", carrier)

        response = await client.delete(
            f"/api/v1/admin/users/{owner.id}", headers=_auth(admin_token)
        )

        assert response.status_code == 409, response.text
        await db.refresh(owner)
        assert owner.is_active is True

    @pytest.mark.asyncio
    async def test_hard_deleting_the_owner_is_refused(
        self, db, client: AsyncClient, super_admin_token: str
    ):
        carrier = await _carrier(db, "Delta Carriers", "5510004")
        owner = await _owner_of(db, "owner-hard@example.com", carrier)
        owner_id = owner.id

        response = await client.post(
            f"/api/v1/admin/users/{owner_id}/hard-delete",
            headers=_auth(super_admin_token),
        )

        assert response.status_code == 409, response.text
        assert await db.get(User, owner_id) is not None


class TestOthersAreLeftAlone:
    @pytest.mark.asyncio
    async def test_owner_of_only_an_archived_carrier_can_be_deactivated(
        self, db, client: AsyncClient, admin_token: str
    ):
        carrier = await _carrier(db, "Gone Trucking", "5510005", archived=True)
        owner = await _owner_of(db, "owner-archived@example.com", carrier)

        response = await client.patch(
            f"/api/v1/admin/users/{owner.id}",
            json={"is_active": False},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        await db.refresh(owner)
        assert owner.is_active is False

    @pytest.mark.asyncio
    async def test_a_member_who_is_not_the_owner_can_be_deleted(
        self, db, client: AsyncClient, admin_token: str
    ):
        carrier = await _carrier(db, "Epsilon Freight", "5510006")
        await _owner_of(db, "the-owner@example.com", carrier)
        member = await _user(db, "member@example.com")
        role = (
            await db.exec(
                select(CarrierRole).where(CarrierRole.name == "carrier_admin")
            )
        ).one()
        db.add(
            UserCarrierRole(
                user_id=member.id, carrier_id=carrier.id, carrier_role_id=role.id
            )
        )
        await db.commit()

        response = await client.delete(
            f"/api/v1/admin/users/{member.id}", headers=_auth(admin_token)
        )

        assert response.status_code == 200, response.text
        await db.refresh(member)
        assert member.is_active is False

    @pytest.mark.asyncio
    async def test_resaving_an_inactive_owner_is_not_refused(
        self, db, client: AsyncClient, admin_token: str
    ):
        carrier = await _carrier(db, "Zeta Lines", "5510007")
        owner = await _owner_of(db, "owner-inactive@example.com", carrier)
        owner.is_active = False
        await owner.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{owner.id}",
            json={"is_active": False, "first_name": "Renamed"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
