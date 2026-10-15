"""Integration tests for the carriers shown and filtered on in User Management.

Covers:
- GET /api/v1/admin/users ``carriers``: read from ``user_carrier_roles`` (not the
  legacy ``user_client_memberships``), one entry per carrier however many roles
  the user holds there, live carriers first, archived and deleted ones marked.
- GET /api/v1/admin/users ``carrier_id`` filter: that carrier's members only,
  alongside the other filters, nobody for an unknown id.
- GET /api/v1/admin/users/carriers: the filter's options, limited to carriers
  with a member the caller can list.
- PATCH /api/v1/admin/users/{id} answers with the same ``carriers``.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import get_password_hash

_usdot_counter = 96600000


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
    *,
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("test_password"),
        role=role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _make_carrier(
    db: AsyncSession, name: str, *, archived: bool = False, deleted: bool = False
) -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(name=name, usdot_number=str(_usdot_counter))
    if archived or deleted:
        carrier.deleted_at = datetime.now(UTC)
    if archived:
        carrier.archived_at = carrier.deleted_at
    await carrier.save(db)
    return carrier


async def _grant_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str = "carrier_owner"
) -> None:
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _list_users(client: AsyncClient, token: str, query: str = "") -> dict:
    response = await client.get(f"/api/v1/admin/users{query}", headers=_auth(token))
    assert response.status_code == 200, response.text
    return response.json()


def _by_email(page: dict) -> dict[str, dict]:
    return {u["email"]: u for u in page["items"]}


class TestAdminListUsersCarriers:
    """GET /api/v1/admin/users — the ``carriers`` of each user."""

    @pytest.mark.asyncio
    async def test_each_user_lists_the_carrier_they_belong_to(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        acme = await _make_carrier(db, "Acme Freight")
        bolt = await _make_carrier(db, "Bolt Logistics")
        ann = await _make_user(db, "ann@acme.example")
        bob = await _make_user(db, "bob@bolt.example")
        await _make_user(db, "nobody@example.com")
        await _grant_role(db, ann, acme)
        await _grant_role(db, bob, bolt)

        users = _by_email(await _list_users(client, admin_token))

        assert users["ann@acme.example"]["carriers"] == [
            {"id": acme.id, "name": "Acme Freight", "status": "active"}
        ]
        assert users["bob@bolt.example"]["carriers"] == [
            {"id": bolt.id, "name": "Bolt Logistics", "status": "active"}
        ]
        assert users["nobody@example.com"]["carriers"] == []

    @pytest.mark.asyncio
    async def test_several_roles_in_one_carrier_list_it_once(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        acme = await _make_carrier(db, "Acme Freight")
        ann = await _make_user(db, "ann@acme.example")
        await _grant_role(db, ann, acme, "carrier_owner")
        await _grant_role(db, ann, acme, "carrier_admin")

        users = _by_email(await _list_users(client, admin_token))

        assert [c["id"] for c in users["ann@acme.example"]["carriers"]] == [acme.id]

    @pytest.mark.asyncio
    async def test_live_carriers_come_first_and_others_are_marked(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        archived = await _make_carrier(db, "Aardvark Hauling", archived=True)
        deleted = await _make_carrier(db, "Badger Transport", deleted=True)
        zulu = await _make_carrier(db, "Zulu Trucking")
        mesa = await _make_carrier(db, "mesa carriers")
        ann = await _make_user(db, "ann@example.com")
        for carrier in (archived, deleted, zulu, mesa):
            await _grant_role(db, ann, carrier)

        users = _by_email(await _list_users(client, admin_token))

        assert [
            (c["name"], c["status"]) for c in users["ann@example.com"]["carriers"]
        ] == [
            ("mesa carriers", "active"),
            ("Zulu Trucking", "active"),
            ("Aardvark Hauling", "archived"),
            ("Badger Transport", "deleted"),
        ]

    @pytest.mark.asyncio
    async def test_legacy_membership_alone_is_not_a_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """``user_client_memberships`` is not where carrier access is decided."""
        acme = await _make_carrier(db, "Acme Freight")
        ann = await _make_user(db, "ann@acme.example")
        await UserClientMembership(
            user_id=ann.id, client_id=acme.id, access_scope="full"
        ).save(db)

        users = _by_email(await _list_users(client, admin_token))

        assert users["ann@acme.example"]["carriers"] == []


class TestAdminListUsersCarrierFilter:
    """GET /api/v1/admin/users?carrier_id="""

    @pytest.mark.asyncio
    async def test_lists_only_that_carriers_members(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        acme = await _make_carrier(db, "Acme Freight")
        bolt = await _make_carrier(db, "Bolt Logistics")
        ann = await _make_user(db, "ann@acme.example")
        amy = await _make_user(db, "amy@acme.example")
        bob = await _make_user(db, "bob@bolt.example")
        await _make_user(db, "nobody@example.com")
        await _grant_role(db, ann, acme)
        # Two roles in the carrier must not list, or count, the user twice.
        await _grant_role(db, amy, acme, "carrier_owner")
        await _grant_role(db, amy, acme, "carrier_admin")
        await _grant_role(db, bob, bolt)

        page = await _list_users(client, admin_token, f"?carrier_id={acme.id}")

        assert sorted(u["email"] for u in page["items"]) == [
            "amy@acme.example",
            "ann@acme.example",
        ]
        assert page["total"] == 2

    @pytest.mark.asyncio
    async def test_combines_with_the_other_filters(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        acme = await _make_carrier(db, "Acme Freight")
        ann = await _make_user(db, "ann@acme.example")
        gone = await _make_user(db, "gone@acme.example", is_active=False)
        staff = await _make_user(db, "staff@example.com", SystemRoleEnum.admin)
        for user in (ann, gone, staff):
            await _grant_role(db, user, acme)

        def emails(page: dict) -> list[str]:
            return sorted(u["email"] for u in page["items"])

        base = f"?carrier_id={acme.id}"
        assert emails(await _list_users(client, admin_token, base)) == [
            "ann@acme.example",
            "gone@acme.example",
            "staff@example.com",
        ]
        assert emails(
            await _list_users(client, admin_token, f"{base}&is_active=false")
        ) == ["gone@acme.example"]
        assert emails(await _list_users(client, admin_token, f"{base}&role=admin")) == [
            "staff@example.com"
        ]
        assert emails(await _list_users(client, admin_token, f"{base}&search=ANN")) == [
            "ann@acme.example"
        ]

    @pytest.mark.asyncio
    async def test_archived_carrier_still_lists_its_members(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """Archiving deactivates the members; the filter is how to find them."""
        old = await _make_carrier(db, "Old Carrier", archived=True)
        gone = await _make_user(db, "gone@old.example", is_active=False)
        await _grant_role(db, gone, old)

        page = await _list_users(
            client, admin_token, f"?carrier_id={old.id}&is_active=false"
        )

        assert [u["email"] for u in page["items"]] == ["gone@old.example"]
        assert page["items"][0]["carriers"] == [
            {"id": old.id, "name": "Old Carrier", "status": "archived"}
        ]

    @pytest.mark.asyncio
    async def test_unknown_carrier_matches_nobody(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        await _make_user(db, "someone@example.com")

        page = await _list_users(client, admin_token, "?carrier_id=987654")

        assert page["items"] == []
        assert page["total"] == 0

    @pytest.mark.asyncio
    async def test_admin_still_cannot_see_super_admins_through_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
        super_admin_user: User,
        super_admin_token: str,
    ):
        acme = await _make_carrier(db, "Acme Freight")
        await _grant_role(db, super_admin_user, acme)

        query = f"?carrier_id={acme.id}"
        assert (await _list_users(client, admin_token, query))["items"] == []
        assert [
            u["email"]
            for u in (await _list_users(client, super_admin_token, query))["items"]
        ] == [super_admin_user.email]


class TestAdminUserCarrierOptions:
    """GET /api/v1/admin/users/carriers"""

    @pytest.mark.asyncio
    async def test_lists_carriers_that_have_members(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        zulu = await _make_carrier(db, "Zulu Trucking")
        acme = await _make_carrier(db, "Acme Freight")
        old = await _make_carrier(db, "Aardvark Hauling", archived=True)
        await _make_carrier(db, "Nobody Home Inc")
        ann = await _make_user(db, "ann@example.com")
        amy = await _make_user(db, "amy@example.com")
        for carrier in (zulu, acme, old):
            await _grant_role(db, ann, carrier)
        await _grant_role(db, amy, acme)

        response = await client.get(
            "/api/v1/admin/users/carriers", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json() == [
            {"id": acme.id, "name": "Acme Freight", "status": "active"},
            {"id": zulu.id, "name": "Zulu Trucking", "status": "active"},
            {"id": old.id, "name": "Aardvark Hauling", "status": "archived"},
        ]

    @pytest.mark.asyncio
    async def test_admin_is_not_offered_a_carrier_of_super_admins_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
        super_admin_user: User,
        super_admin_token: str,
    ):
        hidden = await _make_carrier(db, "Staff Only Carrier")
        await _grant_role(db, super_admin_user, hidden)

        as_admin = await client.get(
            "/api/v1/admin/users/carriers", headers=_auth(admin_token)
        )
        as_super = await client.get(
            "/api/v1/admin/users/carriers", headers=_auth(super_admin_token)
        )

        assert as_admin.json() == []
        assert [c["id"] for c in as_super.json()] == [hidden.id]

    @pytest.mark.asyncio
    async def test_requires_an_admin(self, client: AsyncClient, test_token: str):
        response = await client.get(
            "/api/v1/admin/users/carriers", headers=_auth(test_token)
        )
        assert response.status_code == 403

        assert (await client.get("/api/v1/admin/users/carriers")).status_code == 401


class TestAdminUpdateUserCarriers:
    """PATCH /api/v1/admin/users/{id} — the response's ``carriers``."""

    @pytest.mark.asyncio
    async def test_update_answers_with_the_users_carriers(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        acme = await _make_carrier(db, "Acme Freight")
        ann = await _make_user(db, "ann@acme.example")
        await _grant_role(db, ann, acme)

        response = await client.patch(
            f"/api/v1/admin/users/{ann.id}",
            json={"first_name": "Annette"},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        assert response.json()["carriers"] == [
            {"id": acme.id, "name": "Acme Freight", "status": "active"}
        ]
