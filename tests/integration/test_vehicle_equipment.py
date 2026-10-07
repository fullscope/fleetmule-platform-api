"""Integration tests for a truck's tablets and toll transponders (ENG-807).

Routes live under /api/v1/carriers/{client_id}/equipment; the vehicle list's
``equipment_types`` is covered here too. Every id a handler takes — the body's
``vehicle_id``, the path's ``equipment_id``, a move's target — is driven with
another carrier's value.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

BASE = "/api/v1/carriers/{client_id}/equipment"
VEHICLES = "/api/v1/carriers/{client_id}/vehicles"


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, usdot: str, owner: User | None = None) -> Client:
    carrier = await Client(name=f"Carrier {usdot}", usdot_number=usdot).save(db)
    if owner is not None:
        await UserClientMembership(
            user_id=owner.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


async def _unit(
    db: AsyncSession, carrier: Client, number: str, *, archived: bool = False
) -> Vehicle:
    v = Vehicle(client_id=carrier.id, unit_number=number, type="tractor")
    if archived:
        v.archived_at = datetime.now(UTC)
        v.status = "inactive"
    return await v.save(db)


async def _viewer(db: AsyncSession, carrier: Client, admin_user: User) -> str:
    user = await User(
        email="equipment-viewer@test.com",
        first_name="View",
        last_name="Er",
        hashed_password=get_password_hash("viewer_password"),
        role=SystemRoleEnum.user,
        is_active=True,
    ).save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name="viewer", actor=admin_user
    )
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


async def _add(client, carrier, token, **body):
    return await client.post(
        BASE.format(client_id=carrier.id) + "/", json=body, headers=_auth(token)
    )


class TestCreateAndList:
    @pytest.mark.asyncio
    async def test_create_then_find_by_serial_and_on_the_vehicle_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ100001", admin_user)
        unit = await _unit(db, carrier, "12")
        await _unit(db, carrier, "13")

        r = await _add(
            client,
            carrier,
            admin_token,
            vehicle_id=unit.id,
            equipment_type="E-ZPass",
            serial_number="ez 0091",
            is_activated=True,
        )
        assert r.status_code == 201, r.text
        body = r.json()
        assert (body["unit_number"], body["equipment_type"], body["serial_number"]) == (
            "12",
            "ezpass",
            "EZ0091",
        )
        assert body["vehicle_archived"] is False

        r = await client.get(
            BASE.format(client_id=carrier.id) + "/",
            params={"search": "EZ 0091"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        page = r.json()
        assert page["total"] == 1
        assert page["items"][0]["vehicle_id"] == unit.id

        r = await client.get(
            VEHICLES.format(client_id=carrier.id) + "/", headers=_auth(admin_token)
        )
        types = {v["unit_number"]: v["equipment_types"] for v in r.json()["items"]}
        assert types == {"12": ["ezpass"], "13": []}

    @pytest.mark.asyncio
    async def test_type_filter_takes_a_spoken_spelling_and_refuses_an_unknown(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ100002", admin_user)
        unit = await _unit(db, carrier, "12")
        await _add(
            client, carrier, admin_token, vehicle_id=unit.id, equipment_type="prepass"
        )
        await _add(
            client, carrier, admin_token, vehicle_id=unit.id, equipment_type="tablet"
        )

        url = BASE.format(client_id=carrier.id) + "/"
        r = await client.get(
            url, params={"equipment_type": "Pre-Pass"}, headers=_auth(admin_token)
        )
        assert r.status_code == 200
        assert [i["equipment_type"] for i in r.json()["items"]] == ["prepass"]

        r = await client.get(
            url, params={"equipment_type": "sunpass"}, headers=_auth(admin_token)
        )
        assert r.status_code == 422

    @pytest.mark.asyncio
    async def test_a_duplicate_serial_is_409_naming_where_it_is(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ100003", admin_user)
        a = await _unit(db, carrier, "12")
        b = await _unit(db, carrier, "40")
        first = await _add(
            client,
            carrier,
            admin_token,
            vehicle_id=a.id,
            equipment_type="prepass",
            serial_number="P1",
        )

        r = await _add(
            client,
            carrier,
            admin_token,
            vehicle_id=b.id,
            equipment_type="prepass",
            serial_number="p1",
        )
        assert r.status_code == 409
        detail = r.json()["detail"]
        assert "unit 12" in detail
        assert f"equipment id {first.json()['id']}" in detail

    @pytest.mark.asyncio
    async def test_an_unknown_field_is_422_not_dropped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ100004", admin_user)
        unit = await _unit(db, carrier, "12")
        r = await _add(
            client,
            carrier,
            admin_token,
            vehicle_id=unit.id,
            equipment_type="tablet",
            serial="X",
        )
        assert r.status_code == 422

    @pytest.mark.asyncio
    async def test_an_archived_unit_is_409(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ100005", admin_user)
        unit = await _unit(db, carrier, "12", archived=True)
        r = await _add(
            client, carrier, admin_token, vehicle_id=unit.id, equipment_type="tablet"
        )
        assert r.status_code == 409
        assert "archived" in r.json()["detail"]


class TestVehicleDetail:
    @pytest.mark.asyncio
    async def test_the_detail_reports_kinds_and_a_write_does_not_claim_none(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``get_vehicle`` carries the kinds like the list; a write route
        answering with the same shape leaves them unreported rather than
        saying the truck has none."""
        carrier = await _carrier(db, "EQ150001", admin_user)
        unit = await _unit(db, carrier, "12")
        empty = await _unit(db, carrier, "13")
        await _add(
            client, carrier, admin_token, vehicle_id=unit.id, equipment_type="tablet"
        )
        url = VEHICLES.format(client_id=carrier.id)

        r = await client.get(f"{url}/{unit.id}", headers=_auth(admin_token))
        assert r.status_code == 200
        assert r.json()["equipment_types"] == ["tablet"]
        r = await client.get(f"{url}/{empty.id}", headers=_auth(admin_token))
        assert r.json()["equipment_types"] == []

        r = await client.patch(
            f"{url}/{unit.id}", json={"make": "Volvo"}, headers=_auth(admin_token)
        )
        assert r.status_code == 200, r.text
        assert r.json()["equipment_types"] is None


class TestTenantScope:
    @pytest.mark.asyncio
    async def test_every_id_from_another_carrier_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        ours = await _carrier(db, "EQ200001", admin_user)
        theirs = await _carrier(db, "EQ200002", admin_user)
        our_unit = await _unit(db, ours, "1")
        their_unit = await _unit(db, theirs, "9")
        mine = (
            await _add(
                client,
                ours,
                admin_token,
                vehicle_id=our_unit.id,
                equipment_type="tablet",
            )
        ).json()
        other = (
            await _add(
                client,
                theirs,
                admin_token,
                vehicle_id=their_unit.id,
                equipment_type="tablet",
            )
        ).json()
        url = BASE.format(client_id=ours.id)

        # Create on their truck through our carrier.
        r = await _add(
            client, ours, admin_token, vehicle_id=their_unit.id, equipment_type="tablet"
        )
        assert r.status_code == 404
        # Their device through our carrier.
        r = await client.patch(
            f"{url}/{other['id']}", json={"notes": "x"}, headers=_auth(admin_token)
        )
        assert r.status_code == 404
        r = await client.delete(f"{url}/{other['id']}", headers=_auth(admin_token))
        assert r.status_code == 404
        # Our device onto their truck.
        r = await client.patch(
            f"{url}/{mine['id']}",
            json={"vehicle_id": their_unit.id},
            headers=_auth(admin_token),
        )
        assert r.status_code == 404

        r = await client.get(url + "/", headers=_auth(admin_token))
        assert [i["id"] for i in r.json()["items"]] == [mine["id"]]


class TestMoveAndDelete:
    @pytest.mark.asyncio
    async def test_move_then_clean_up_after_the_truck_is_archived(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ300001", admin_user)
        a = await _unit(db, carrier, "12")
        b = await _unit(db, carrier, "40")
        url = BASE.format(client_id=carrier.id)
        tablet = (
            await _add(
                client, carrier, admin_token, vehicle_id=a.id, equipment_type="tablet"
            )
        ).json()
        tag = (
            await _add(
                client, carrier, admin_token, vehicle_id=a.id, equipment_type="ezpass"
            )
        ).json()

        a.archived_at = datetime.now(UTC)
        await a.save(db)

        r = await client.patch(
            f"{url}/{tablet['id']}",
            json={"vehicle_id": b.id},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert r.json()["unit_number"] == "40"

        r = await client.delete(f"{url}/{tag['id']}", headers=_auth(admin_token))
        assert r.status_code == 204

        r = await client.patch(
            f"{url}/{tablet['id']}",
            json={"vehicle_id": a.id},
            headers=_auth(admin_token),
        )
        assert r.status_code == 409

    @pytest.mark.asyncio
    async def test_a_move_records_activation_as_unknown(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ300004", admin_user)
        a = await _unit(db, carrier, "12")
        b = await _unit(db, carrier, "40")
        created = (
            await _add(
                client,
                carrier,
                admin_token,
                vehicle_id=a.id,
                equipment_type="prepass",
                is_activated=True,
            )
        ).json()
        r = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{created['id']}",
            json={"vehicle_id": b.id},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert (r.json()["unit_number"], r.json()["is_activated"]) == ("40", None)

    @pytest.mark.asyncio
    async def test_activation_can_be_set_back_to_unknown(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ300002", admin_user)
        unit = await _unit(db, carrier, "12")
        created = (
            await _add(
                client,
                carrier,
                admin_token,
                vehicle_id=unit.id,
                equipment_type="prepass",
                is_activated=True,
            )
        ).json()
        r = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{created['id']}",
            json={"is_activated": None},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        assert r.json()["is_activated"] is None

    @pytest.mark.asyncio
    async def test_an_explicit_null_unit_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ300003", admin_user)
        unit = await _unit(db, carrier, "12")
        created = (
            await _add(
                client,
                carrier,
                admin_token,
                vehicle_id=unit.id,
                equipment_type="tablet",
            )
        ).json()
        r = await client.patch(
            f"{BASE.format(client_id=carrier.id)}/{created['id']}",
            json={"vehicle_id": None},
            headers=_auth(admin_token),
        )
        assert r.status_code == 422


class TestPermissions:
    @pytest.mark.asyncio
    async def test_a_viewer_reads_and_cannot_write(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "EQ400001", admin_user)
        unit = await _unit(db, carrier, "12")
        created = (
            await _add(
                client,
                carrier,
                admin_token,
                vehicle_id=unit.id,
                equipment_type="tablet",
            )
        ).json()
        viewer = await _viewer(db, carrier, admin_user)
        url = BASE.format(client_id=carrier.id)

        r = await client.get(url + "/", headers=_auth(viewer))
        assert r.status_code == 200
        assert r.json()["total"] == 1

        r = await _add(
            client, carrier, viewer, vehicle_id=unit.id, equipment_type="tablet"
        )
        assert r.status_code == 403
        r = await client.patch(
            f"{url}/{created['id']}", json={"notes": "x"}, headers=_auth(viewer)
        )
        assert r.status_code == 403
        r = await client.delete(f"{url}/{created['id']}", headers=_auth(viewer))
        assert r.status_code == 403

    @pytest.mark.asyncio
    async def test_a_user_with_no_role_at_the_carrier_gets_nothing(
        self, client: AsyncClient, db: AsyncSession, test_token: str
    ):
        carrier = await _carrier(db, "EQ400002")
        r = await client.get(
            BASE.format(client_id=carrier.id) + "/", headers=_auth(test_token)
        )
        # The route's permission gate runs before the carrier lookup.
        assert r.status_code == 403
