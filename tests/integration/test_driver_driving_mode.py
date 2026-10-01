"""Solo/team (``driving_mode``) and the ``lease_to_own`` driver type (ENG-908).

What the routes add over ``fleetmule-core``'s own tests: the query parameters
reach the list builders, each list row and the record itself carry both
fields, and a value outside the set is refused rather than matching nobody.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(name=f"Mode {usdot}", usdot_number=usdot)
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _person(
    db: AsyncSession,
    carrier: Client,
    name: str,
    status: DriverStatus,
    driver_type: str = "company",
    driving_mode: str | None = None,
) -> Driver:
    d = Driver(
        client_id=carrier.id,
        first_name=name,
        last_name="Test",
        email=f"{name.lower()}@example.com",
        status=status,
        driver_type=driver_type,
        driving_mode=driving_mode,
    )
    await d.save(db)
    return d


def _names(response) -> list[str]:
    assert response.status_code == 200, response.text
    return sorted(row["first_name"] for row in response.json()["items"])


class TestDriverList:
    @pytest.mark.asyncio
    async def test_filters_on_driving_mode_and_returns_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "9080001")
        # Solo first, so an ignored filter puts the wrong row in front.
        await _person(db, carrier, "Solo", DriverStatus.active, driving_mode="solo")
        await _person(
            db,
            carrier,
            "Team",
            DriverStatus.active,
            driver_type="owner_operator",
            driving_mode="team",
        )
        await _person(db, carrier, "Unset", DriverStatus.active)
        url = f"/api/v1/carriers/{carrier.id}/drivers/"
        auth = {"Authorization": f"Bearer {admin_token}"}

        team = await client.get(url, params={"driving_mode": "team"}, headers=auth)
        everyone = await client.get(url, headers=auth)

        assert _names(team) == ["Team"]
        (row,) = team.json()["items"]
        assert row["driving_mode"] == "team"
        assert row["driver_type"] == "owner_operator"
        assert _names(everyone) == ["Solo", "Team", "Unset"]
        unset = next(r for r in everyone.json()["items"] if r["first_name"] == "Unset")
        assert unset["driving_mode"] is None

    @pytest.mark.asyncio
    async def test_an_unknown_mode_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "9080002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            params={"driving_mode": "teams"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_filters_on_lease_to_own_and_refuses_a_misspelling(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        # driver_type was a bare string here: a near miss matched nobody and
        # answered an empty 200, which reads as "this carrier has none".
        carrier = await _carrier(db, admin_user, "9080006")
        await _person(db, carrier, "Lease", DriverStatus.active, driver_type="lease")
        await _person(
            db, carrier, "Lto", DriverStatus.active, driver_type="lease_to_own"
        )
        url = f"/api/v1/carriers/{carrier.id}/drivers/"
        auth = {"Authorization": f"Bearer {admin_token}"}

        lto = await client.get(
            url, params={"driver_type": "lease_to_own"}, headers=auth
        )
        bad = await client.get(
            url, params={"driver_type": "lease-to-own"}, headers=auth
        )

        assert _names(lto) == ["Lto"]
        assert bad.status_code == 422


class TestCandidateList:
    @pytest.mark.asyncio
    async def test_filters_on_type_and_mode_and_returns_both(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "9080003")
        await _person(db, carrier, "CoSolo", DriverStatus.lead, driving_mode="solo")
        await _person(
            db,
            carrier,
            "LtoTeam",
            DriverStatus.lead,
            driver_type="lease_to_own",
            driving_mode="team",
        )
        await _person(
            db, carrier, "CoTeam", DriverStatus.screening, driving_mode="team"
        )
        url = f"/api/v1/carriers/{carrier.id}/candidates/"
        auth = {"Authorization": f"Bearer {admin_token}"}

        team = await client.get(url, params={"driving_mode": "team"}, headers=auth)
        lto = await client.get(
            url, params={"driver_type": "lease_to_own"}, headers=auth
        )
        both = await client.get(
            url,
            params={"driver_type": "company", "driving_mode": "team"},
            headers=auth,
        )

        assert _names(team) == ["CoTeam", "LtoTeam"]
        assert _names(lto) == ["LtoTeam"]
        assert _names(both) == ["CoTeam"]
        (row,) = lto.json()["items"]
        assert row["driver_type"] == "lease_to_own"
        assert row["driving_mode"] == "team"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "params", [{"driving_mode": "duo"}, {"driver_type": "lease_purchase"}]
    )
    async def test_an_unknown_value_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        params: dict,
    ):
        carrier = await _carrier(db, admin_user, "9080004")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            params=params,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422


class TestWrites:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kind", "usdot"), [("candidates", "9080011"), ("drivers", "9080012")]
    )
    async def test_create_stores_type_and_mode(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        kind: str,
        usdot: str,
    ):
        carrier = await _carrier(db, admin_user, usdot)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{kind}/",
            json={
                "first_name": "New",
                "last_name": "Hire",
                "email": f"new-{kind}@example.com",
                "driver_type": "owner_operator",
                "driving_mode": "team",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["driver_type"] == "owner_operator"
        assert body["driving_mode"] == "team"
        stored = await db.get(Driver, body["id"])
        await db.refresh(stored)
        assert stored.driving_mode == "team"

    @pytest.mark.asyncio
    async def test_update_sets_and_clears_the_mode(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db, admin_user, "9080005")
        driver = await _person(db, carrier, "Pat", DriverStatus.active)
        url = f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}"
        auth = {"Authorization": f"Bearer {admin_token}"}

        set_ = await client.patch(
            url,
            json={"driver_type": "lease_to_own", "driving_mode": "team"},
            headers=auth,
        )
        assert set_.status_code == 200, set_.text
        assert set_.json()["driver_type"] == "lease_to_own"
        assert set_.json()["driving_mode"] == "team"

        cleared = await client.patch(url, json={"driving_mode": None}, headers=auth)
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["driving_mode"] is None
        assert cleared.json()["driver_type"] == "lease_to_own"
