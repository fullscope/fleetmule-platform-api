"""Integration tests for archiving a carrier and what archive/delete do to users.

Covers:
- POST /api/v1/carriers/{id}/archive: 200, sets archived_at *and* deleted_at,
  hides the carrier like a delete, 404 on a second archive or on a deleted
  carrier, owner/staff only.
- DELETE on an archived carrier moves it to deleted; on a deleted one, 404.
- Archive and delete deactivate members with no other live carrier — the
  caller included, which the response reports — and leave alone members of
  another live carrier and super_admin/admin accounts.
- GET /api/v1/admin/carriers ``status`` filter (active by default) and field.
- GET /api/v1/admin/stats/hierarchy ``status`` filter and field.
- GET /api/v1/admin/users ``is_active`` filter.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

_usdot_counter = 93000000


async def _make_user(
    db: AsyncSession, *, email: str, role: SystemRoleEnum = SystemRoleEnum.user
) -> User:
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("test_password"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, *, name: str) -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(name=name, usdot_number=str(_usdot_counter))
    await carrier.save(db)
    return carrier


async def _grant_role(
    db: AsyncSession, *, user_id: int, carrier_id: int, role_name: str
) -> None:
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user_id, carrier_id=carrier_id, carrier_role_id=role.id
    ).save(db)


def _auth(user_or_token: User | str) -> dict[str, str]:
    token = (
        user_or_token
        if isinstance(user_or_token, str)
        else create_access_token(
            token_version=0, subject=user_or_token.id, expires_delta=timedelta(hours=1)
        )
    )
    return {"Authorization": f"Bearer {token}"}


async def _reload(db: AsyncSession, model, pk: int):
    db.expire_all()
    return (await db.execute(select(model).where(model.id == pk))).scalars().one()


class TestArchiveCarrier:
    @pytest.mark.asyncio
    async def test_archive_sets_both_timestamps_and_hides_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, name="Archive Me")
        carrier_id = carrier.id
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/archive", headers=_auth(super_admin_token)
        )
        assert resp.status_code == 200

        row = await _reload(db, Client, carrier_id)
        assert row.archived_at is not None
        assert row.deleted_at is not None

        get_resp = await client.get(
            f"/api/v1/carriers/{carrier_id}", headers=_auth(super_admin_token)
        )
        assert get_resp.status_code == 404

        again = await client.post(
            f"/api/v1/carriers/{carrier_id}/archive", headers=_auth(super_admin_token)
        )
        assert again.status_code == 404

    @pytest.mark.asyncio
    async def test_non_owner_member_cannot_archive(
        self, client: AsyncClient, db: AsyncSession
    ):
        member = await _make_user(db, email="arch-member@example.com")
        carrier = await _make_carrier(db, name="Not Yours")
        await _grant_role(
            db, user_id=member.id, carrier_id=carrier.id, role_name="carrier_admin"
        )
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/archive", headers=_auth(member)
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_owner_can_archive(self, client: AsyncClient, db: AsyncSession):
        owner = await _make_user(db, email="arch-owner@example.com")
        carrier = await _make_carrier(db, name="Owned")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/archive", headers=_auth(owner)
        )
        assert resp.status_code == 200
        # The owner's only carrier: archiving it closes their own account,
        # and the response says so for the client to sign them out.
        assert resp.json() == {
            "deactivated_user_ids": [owner.id],
            "caller_deactivated": True,
        }
        assert (await _reload(db, User, owner.id)).is_active is False
        me = await client.get("/api/v1/users/me", headers=_auth(owner))
        assert me.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_closing_a_deleted_carrier_is_404_and_keeps_it_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, name="Already Gone")
        carrier_id = carrier.id
        await db.commit()
        headers = _auth(super_admin_token)
        url = f"/api/v1/carriers/{carrier_id}"

        assert (await client.delete(url, headers=headers)).status_code == 200
        deleted_at = (await _reload(db, Client, carrier_id)).deleted_at

        assert (await client.delete(url, headers=headers)).status_code == 404
        assert (await client.post(f"{url}/archive", headers=headers)).status_code == 404

        row = await _reload(db, Client, carrier_id)
        assert row.deleted_at == deleted_at
        assert row.archived_at is None

    @pytest.mark.asyncio
    async def test_deleting_an_archived_carrier_marks_it_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, name="Archive Then Delete")
        carrier_id = carrier.id
        await db.commit()

        assert (
            await client.post(
                f"/api/v1/carriers/{carrier_id}/archive",
                headers=_auth(super_admin_token),
            )
        ).status_code == 200
        assert (
            await client.delete(
                f"/api/v1/carriers/{carrier_id}", headers=_auth(super_admin_token)
            )
        ).status_code == 200

        row = await _reload(db, Client, carrier_id)
        assert row.deleted_at is not None
        assert row.archived_at is None


class TestClosingCarrierDeactivatesUsers:
    @pytest.mark.parametrize("action", ["archive", "delete"])
    @pytest.mark.asyncio
    async def test_stranded_members_are_deactivated_others_are_not(
        self,
        action: str,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, name=f"Closing {action}")
        other = await _make_carrier(db, name=f"Still live {action}")
        only_here = await _make_user(db, email=f"only-{action}@example.com")
        elsewhere = await _make_user(db, email=f"elsewhere-{action}@example.com")
        staff = await _make_user(
            db, email=f"staff-{action}@example.com", role=SystemRoleEnum.admin
        )
        for user in (only_here, elsewhere, staff):
            await _grant_role(
                db, user_id=user.id, carrier_id=carrier.id, role_name="viewer"
            )
        await _grant_role(
            db, user_id=elsewhere.id, carrier_id=other.id, role_name="viewer"
        )
        ids = (carrier.id, only_here.id, elsewhere.id, staff.id)
        await db.commit()

        if action == "archive":
            resp = await client.post(
                f"/api/v1/carriers/{ids[0]}/archive", headers=_auth(super_admin_token)
            )
        else:
            resp = await client.delete(
                f"/api/v1/carriers/{ids[0]}", headers=_auth(super_admin_token)
            )
        assert resp.status_code == 200
        assert resp.json() == {
            "deactivated_user_ids": [ids[1]],
            "caller_deactivated": False,
        }

        assert (await _reload(db, User, ids[1])).is_active is False
        assert (await _reload(db, User, ids[2])).is_active is True
        assert (await _reload(db, User, ids[3])).is_active is True


class TestAdminCarrierStatusFilter:
    @pytest.mark.asyncio
    async def test_status_filter_and_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        live = await _make_carrier(db, name="Filter Live")
        archived = await _make_carrier(db, name="Filter Archived")
        deleted = await _make_carrier(db, name="Filter Deleted")
        live_id, archived_id, deleted_id = live.id, archived.id, deleted.id
        await db.commit()
        headers = _auth(super_admin_token)
        await client.post(f"/api/v1/carriers/{archived_id}/archive", headers=headers)
        await client.delete(f"/api/v1/carriers/{deleted_id}", headers=headers)

        async def listed(query: str) -> dict[int, str]:
            resp = await client.get(
                f"/api/v1/admin/carriers?size=100&search=Filter{query}",
                headers=headers,
            )
            assert resp.status_code == 200
            return {c["id"]: c["status"] for c in resp.json()["items"]}

        assert await listed("") == {live_id: "active"}
        assert await listed("&status=active") == {live_id: "active"}
        assert await listed("&status=archived") == {archived_id: "archived"}
        assert await listed("&status=deleted") == {deleted_id: "deleted"}

    @pytest.mark.asyncio
    async def test_hierarchy_status_filter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        live = await _make_carrier(db, name="Hier Live")
        archived = await _make_carrier(db, name="Hier Archived")
        member = await _make_user(db, email="hier-member@example.com")
        await _grant_role(
            db, user_id=member.id, carrier_id=archived.id, role_name="viewer"
        )
        live_id, archived_id, member_id = live.id, archived.id, member.id
        await db.commit()
        headers = _auth(super_admin_token)
        await client.post(f"/api/v1/carriers/{archived_id}/archive", headers=headers)

        default = (
            await client.get("/api/v1/admin/stats/hierarchy", headers=headers)
        ).json()
        default_ids = {c["id"] for c in default["carriers"]}
        assert live_id in default_ids
        assert archived_id not in default_ids

        both = (
            await client.get(
                "/api/v1/admin/stats/hierarchy?status=active&status=archived",
                headers=headers,
            )
        ).json()
        statuses = {c["id"]: c["status"] for c in both["carriers"]}
        assert statuses[live_id] == "active"
        assert statuses[archived_id] == "archived"
        # The member the archive deactivated is still returned with its edge.
        users = {u["id"]: u for u in both["users"]}
        assert users[member_id]["is_active"] is False
        assert {"user_id": member_id, "carrier_id": archived_id} in [
            {"user_id": m["user_id"], "carrier_id": m["carrier_id"]}
            for m in both["memberships"]
        ]


class TestAdminUsersActiveFilter:
    @pytest.mark.asyncio
    async def test_is_active_filter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        active = await _make_user(db, email="filter-active@example.com")
        inactive = await _make_user(db, email="filter-inactive@example.com")
        inactive.is_active = False
        await inactive.save(db)
        active_id, inactive_id = active.id, inactive.id
        await db.commit()
        headers = _auth(super_admin_token)

        async def ids(query: str) -> set[int]:
            resp = await client.get(
                f"/api/v1/admin/users?size=100&search=filter-{query}", headers=headers
            )
            assert resp.status_code == 200
            return {u["id"] for u in resp.json()["items"]}

        assert await ids("") == {active_id, inactive_id}
        assert await ids("&is_active=true") == {active_id}
        assert await ids("&is_active=false") == {inactive_id}
