"""Candidate and driver list/detail reads: the view-permission gates.

These four routes carry DOB, licence, contact details and screening results.
They used to check carrier membership only, so a billing manager could read the
whole hiring pipeline and roster while the readiness panel beside it refused.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Read Gate Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _join_as_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _join_as(
    db: AsyncSession, user: User, carrier: Client, *, role: str, actor: User
) -> None:
    """Add *user* to *carrier* under a specific role.

    The refused cases need a real member holding a real role: a 403 for a
    non-member would come from the membership check and keep passing if the
    permission gate were removed.
    """
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


async def _make_person(db: AsyncSession, carrier_id: int, status: DriverStatus):
    person = Driver(
        client_id=carrier_id,
        first_name="Gate",
        last_name="Person",
        email="gate.person@example.com",
        status=status,
    )
    await person.save(db)
    return person


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _read_both(
    client: AsyncClient, token: str, carrier_id: int, family: str, person_id: int
):
    base = f"/api/v1/carriers/{carrier_id}/{family}"
    listing = await client.get(f"{base}/", headers=_auth(token))
    detail = await client.get(f"{base}/{person_id}", headers=_auth(token))
    return listing, detail


class TestCandidateReads:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("role", "usdot"),
        [("billing_manager", "RG100001"), ("fleet_manager", "RG100002")],
    )
    async def test_a_role_without_hiring_view_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        role: str,
        usdot: str,
    ):
        carrier = await _make_carrier(db, usdot=usdot)
        await _join_as_owner(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role=role, actor=admin_user)
        candidate = await _make_person(db, carrier.id, DriverStatus.lead)

        listing, detail = await _read_both(
            client, test_token, carrier.id, "candidates", candidate.id
        )

        assert listing.status_code == 403
        assert detail.status_code == 403

    @pytest.mark.asyncio
    async def test_a_recruiter_can_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, usdot="RG100003")
        await _join_as_owner(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="recruiter", actor=admin_user)
        candidate = await _make_person(db, carrier.id, DriverStatus.lead)

        listing, detail = await _read_both(
            client, test_token, carrier.id, "candidates", candidate.id
        )

        assert listing.status_code == 200
        assert [c["id"] for c in listing.json()["items"]] == [candidate.id]
        assert detail.status_code == 200
        assert detail.json()["id"] == candidate.id


class TestDriverReads:
    @pytest.mark.asyncio
    async def test_a_role_without_drivers_view_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, usdot="RG200001")
        await _join_as_owner(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="billing_manager", actor=admin_user)
        driver = await _make_person(db, carrier.id, DriverStatus.active)

        listing, detail = await _read_both(
            client, test_token, carrier.id, "drivers", driver.id
        )

        assert listing.status_code == 403
        assert detail.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("role", "usdot"),
        [("driver_ops", "RG200002"), ("fleet_manager", "RG200003")],
    )
    async def test_a_role_with_drivers_view_can_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        role: str,
        usdot: str,
    ):
        carrier = await _make_carrier(db, usdot=usdot)
        await _join_as_owner(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role=role, actor=admin_user)
        driver = await _make_person(db, carrier.id, DriverStatus.active)

        listing, detail = await _read_both(
            client, test_token, carrier.id, "drivers", driver.id
        )

        assert listing.status_code == 200
        assert [d["id"] for d in listing.json()["items"]] == [driver.id]
        assert detail.status_code == 200
        assert detail.json()["id"] == driver.id
