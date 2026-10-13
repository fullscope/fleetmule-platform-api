"""Tags on drivers, candidates and units (ENG-818).

Writes live under each record's own prefix (``…/vehicles/{id}/tags``,
``…/drivers/{id}/tags``, ``…/candidates/{id}/tags``), the catalogs under
``…/tags/{drivers,vehicles}``; the lists filter on ``tag`` and every row and
single read carries ``tags``. Each write is driven by a role that may make it
and one that may not, and with another carrier's id.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash
from tests.conftest import requires_eng818_core

pytestmark = requires_eng818_core

ROOT = "/api/v1/carriers/{client_id}"


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier: Client, path: str) -> str:
    return ROOT.format(client_id=carrier.id) + path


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


async def _person(
    db: AsyncSession, carrier: Client, first: str, status: DriverStatus
) -> Driver:
    return await Driver(
        client_id=carrier.id,
        first_name=first,
        last_name="Diaz",
        email=f"{first.lower()}@example.com",
        status=status,
    ).save(db)


async def _member(
    db: AsyncSession, carrier: Client, admin_user: User, role: str
) -> str:
    user = await User(
        email=f"tags-{role}@test.com",
        first_name=role,
        last_name="User",
        hashed_password=get_password_hash("pw_for_tests"),
        role=SystemRoleEnum.user,
        is_active=True,
    ).save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=admin_user
    )
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=1))


async def _tag(client, url: str, token: str, *pairs) -> object:
    body = {"tags": [{"key": k, "value": v} for k, v in pairs]}
    return await client.post(url, json=body, headers=_auth(token))


def _pairs(rows) -> list[tuple[str, str | None]]:
    return [(t["key"], t["value"]) for t in rows]


class TestUnits:
    @pytest.mark.asyncio
    async def test_tag_retag_and_untag_answer_with_every_tag(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100001", admin_user)
        unit = await _unit(db, carrier, "12")
        url = _url(carrier, f"/vehicles/{unit.id}/tags")

        r = await _tag(client, url, admin_token, ("Team", "North"), ("Leased", ""))
        assert r.status_code == 200, r.text
        assert _pairs(r.json()) == [("Leased", None), ("Team", "North")]

        r = await _tag(client, url, admin_token, ("Team", "South"))
        assert _pairs(r.json()) == [("Leased", None), ("Team", "South")]

        r = await client.delete(
            url,
            params=[("key", "Leased"), ("key", "Missing")],
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert _pairs(r.json()) == [("Team", "South")]

        r = await client.get(
            _url(carrier, f"/vehicles/{unit.id}"), headers=_auth(admin_token)
        )
        assert _pairs(r.json()["tags"]) == [("Team", "South")]

    @pytest.mark.asyncio
    async def test_the_list_filters_on_tags_and_every_row_carries_them(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100002", admin_user)
        units = {n: await _unit(db, carrier, n) for n in ("1", "2", "3", "4")}
        for number, pairs in (
            ("1", (("Team", "North"), ("Leased", None))),
            ("2", (("Team", "North"),)),
            ("3", (("Team", "South"),)),
        ):
            r = await _tag(
                client,
                _url(carrier, f"/vehicles/{units[number].id}/tags"),
                admin_token,
                *pairs,
            )
            assert r.status_code == 200, r.text

        async def listed(*tags: str) -> dict[str, list]:
            r = await client.get(
                _url(carrier, "/vehicles/"),
                params=[("tag", t) for t in tags],
                headers=_auth(admin_token),
            )
            assert r.status_code == 200, r.text
            return {
                row["unit_number"]: _pairs(row["tags"]) for row in r.json()["items"]
            }

        everything = await listed()
        assert everything == {
            "1": [("Leased", None), ("Team", "North")],
            "2": [("Team", "North")],
            "3": [("Team", "South")],
            "4": [],
        }
        assert set(await listed("Team")) == {"1", "2", "3"}
        assert set(await listed("Team=North")) == {"1", "2"}
        assert set(await listed("Team=North", "Leased")) == {"1"}
        assert set(await listed("Leased=")) == {"1"}
        assert await listed("team") == {}

    @pytest.mark.asyncio
    async def test_a_filter_with_no_key_or_too_many_filters_is_a_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100003", admin_user)
        for params in ([("tag", "=North")], [("tag", f"k{i}") for i in range(11)]):
            r = await client.get(
                _url(carrier, "/vehicles/"), params=params, headers=_auth(admin_token)
            )
            assert r.status_code == 400, r.text

    @pytest.mark.asyncio
    async def test_an_archived_unit_cannot_be_tagged_but_can_be_untagged(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100004", admin_user)
        unit = await _unit(db, carrier, "12")
        url = _url(carrier, f"/vehicles/{unit.id}/tags")
        assert (await _tag(client, url, admin_token, ("Team", None))).status_code == 200
        unit.archived_at = datetime.now(UTC)
        await unit.save(db)

        assert (await _tag(client, url, admin_token, ("Yard", None))).status_code == 400
        r = await client.delete(url, params={"key": "Team"}, headers=_auth(admin_token))
        assert r.status_code == 200, r.text
        assert r.json() == []

    @pytest.mark.asyncio
    async def test_another_carriers_unit_is_a_404_and_its_tags_stay_out(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "TG100005", admin_user)
        theirs = await _carrier(db, "TG100006")
        their_unit = await _unit(db, theirs, "99")

        r = await _tag(
            client,
            _url(mine, f"/vehicles/{their_unit.id}/tags"),
            admin_token,
            ("Team", None),
        )
        assert r.status_code == 404
        r = await client.delete(
            _url(mine, f"/vehicles/{their_unit.id}/tags"),
            params={"key": "Team"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_a_viewer_reads_tags_and_cannot_write_them(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100007", admin_user)
        unit = await _unit(db, carrier, "12")
        url = _url(carrier, f"/vehicles/{unit.id}/tags")
        await _tag(client, url, admin_token, ("Team", "North"))
        viewer = await _member(db, carrier, admin_user, "viewer")

        assert (await _tag(client, url, viewer, ("Yard", None))).status_code == 403
        r = await client.delete(url, params={"key": "Team"}, headers=_auth(viewer))
        assert r.status_code == 403

        r = await client.get(_url(carrier, "/tags/vehicles"), headers=_auth(viewer))
        assert r.status_code == 200, r.text
        assert r.json() == {
            "keys": [{"key": "Team", "values": ["North"], "more_values": False}],
            "more_keys": False,
        }

    @pytest.mark.asyncio
    async def test_a_repeated_key_a_bad_key_and_the_caps_are_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG100008", admin_user)
        unit = await _unit(db, carrier, "12")
        url = _url(carrier, f"/vehicles/{unit.id}/tags")

        r = await _tag(client, url, admin_token, ("Team", "a"), ("Team", "b"))
        assert r.status_code == 422
        r = await _tag(client, url, admin_token, ("a=b", None))
        assert r.status_code == 422

        full = [(f"k{i}", None) for i in range(50)]
        assert (await _tag(client, url, admin_token, *full)).status_code == 200
        r = await _tag(client, url, admin_token, ("one-more", None))
        assert r.status_code == 400
        assert "at most 50" in r.json()["detail"]

        r = await client.delete(
            url,
            params=[("key", f"k{i}") for i in range(51)],
            headers=_auth(admin_token),
        )
        assert r.status_code == 422


class TestPeople:
    @pytest.mark.asyncio
    async def test_a_persons_tags_are_one_set_on_both_route_families(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG200001", admin_user)
        lead = await _person(db, carrier, "Lea", DriverStatus.lead)

        r = await _tag(
            client,
            _url(carrier, f"/candidates/{lead.id}/tags"),
            admin_token,
            ("Source", "Indeed"),
        )
        assert r.status_code == 200, r.text
        r = await _tag(
            client,
            _url(carrier, f"/drivers/{lead.id}/tags"),
            admin_token,
            ("Team", "North"),
        )
        assert _pairs(r.json()) == [("Source", "Indeed"), ("Team", "North")]

        for path in (f"/candidates/{lead.id}", f"/drivers/{lead.id}"):
            r = await client.get(_url(carrier, path), headers=_auth(admin_token))
            assert r.status_code == 200, r.text
            assert _pairs(r.json()["tags"]) == [
                ("Source", "Indeed"),
                ("Team", "North"),
            ]

        r = await client.delete(
            _url(carrier, f"/candidates/{lead.id}/tags"),
            params={"key": "Team"},
            headers=_auth(admin_token),
        )
        assert _pairs(r.json()) == [("Source", "Indeed")]

    @pytest.mark.asyncio
    async def test_driver_and_candidate_lists_filter_and_carry_tags(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG200002", admin_user)
        active = await _person(db, carrier, "Ada", DriverStatus.active)
        await _person(db, carrier, "Bo", DriverStatus.active)
        lead = await _person(db, carrier, "Cy", DriverStatus.lead)
        await _person(db, carrier, "Di", DriverStatus.lead)
        for person in (active, lead):
            await _tag(
                client,
                _url(carrier, f"/drivers/{person.id}/tags"),
                admin_token,
                ("Team", "North"),
            )

        for path, tagged, untagged in (
            ("/drivers/", "Ada", "Bo"),
            ("/candidates/", "Cy", "Di"),
        ):
            r = await client.get(_url(carrier, path), headers=_auth(admin_token))
            rows = {row["first_name"]: _pairs(row["tags"]) for row in r.json()["items"]}
            assert rows == {tagged: [("Team", "North")], untagged: []}

            r = await client.get(
                _url(carrier, path),
                params={"tag": "Team=North"},
                headers=_auth(admin_token),
            )
            assert r.status_code == 200, r.text
            assert [row["first_name"] for row in r.json()["items"]] == [tagged]

        r = await client.get(_url(carrier, "/tags/drivers"), headers=_auth(admin_token))
        assert r.json()["keys"] == [
            {"key": "Team", "values": ["North"], "more_values": False}
        ]

    @pytest.mark.asyncio
    async def test_each_route_family_asks_its_own_edit_permission(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "TG200003", admin_user)
        lead = await _person(db, carrier, "Lea", DriverStatus.lead)
        driver_url = _url(carrier, f"/drivers/{lead.id}/tags")
        candidate_url = _url(carrier, f"/candidates/{lead.id}/tags")
        # The recruiter holds hiring.manage but not drivers.edit; driver_ops
        # the reverse.
        recruiter = await _member(db, carrier, admin_user, "recruiter")
        driver_ops = await _member(db, carrier, admin_user, "driver_ops")

        assert (
            await _tag(client, candidate_url, recruiter, ("A", None))
        ).status_code == 200
        assert (
            await _tag(client, driver_url, recruiter, ("B", None))
        ).status_code == 403
        assert (
            await _tag(client, driver_url, driver_ops, ("C", None))
        ).status_code == 200
        assert (
            await _tag(client, candidate_url, driver_ops, ("D", None))
        ).status_code == 403

    @pytest.mark.asyncio
    async def test_another_carriers_person_is_a_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "TG200004", admin_user)
        theirs = await _carrier(db, "TG200005")
        stranger = await _person(db, theirs, "Zed", DriverStatus.lead)

        for path in (f"/drivers/{stranger.id}/tags", f"/candidates/{stranger.id}/tags"):
            r = await _tag(client, _url(mine, path), admin_token, ("Team", None))
            assert r.status_code == 404, path
