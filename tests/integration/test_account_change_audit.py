"""Account and carrier-access changes leave an audit entry (ENG-999).

The admin user routes (``/api/v1/admin/users*``) and closing or handing over a
carrier record their own entries: AuditMiddleware only sees
``/api/v1/carriers/...``, so before this nothing recorded an admin creating an
admin, resetting a password, deleting a user or deleting a carrier.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access

_usdot_counter = 99900000


async def _make_user(
    db: AsyncSession,
    email: str,
    *,
    role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name="Audit",
        last_name="Target",
        hashed_password=get_password_hash("Original-pass-1"),
        role=role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, name: str) -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(name=name, usdot_number=str(_usdot_counter))
    await carrier.save(db)
    return carrier


def _auth(user_or_token: User | str) -> dict[str, str]:
    token = (
        user_or_token
        if isinstance(user_or_token, str)
        else create_access_token(
            token_version=0, subject=user_or_token.id, expires_delta=timedelta(hours=1)
        )
    )
    return {"Authorization": f"Bearer {token}"}


async def _entries(db: AsyncSession, action: str, target_id: int) -> list[AuditLog]:
    rows = await db.exec(
        select(AuditLog)
        .where(AuditLog.action == action, AuditLog.target_id == str(target_id))
        .execution_options(populate_existing=True)
    )
    return list(rows.all())


async def _all_for(db: AsyncSession, target_type: str, target_id: int) -> list:
    rows = await db.exec(
        select(AuditLog)
        .where(
            AuditLog.target_type == target_type,
            AuditLog.target_id == str(target_id),
        )
        .execution_options(populate_existing=True)
    )
    return list(rows.all())


class TestAdminUserWritesAreAudited:
    @pytest.mark.asyncio
    async def test_create_records_who_made_whom_and_no_password(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        resp = await client.post(
            "/api/v1/admin/users",
            headers=_auth(admin_token),
            json={
                "email": "audit-created@example.com",
                "first_name": "New",
                "last_name": "Admin",
                "role": "admin",
                "password": "Sup3r-secret-pass!",
            },
        )
        assert resp.status_code == 200
        new_id = resp.json()["id"]

        [entry] = await _entries(db, "user.created", new_id)
        assert entry.actor_user_id == admin_user.id
        assert entry.target_type == "user"
        assert entry.metadata_ == {
            "email": "audit-created@example.com",
            "role": "admin",
        }
        assert "Sup3r-secret-pass!" not in str(entry.metadata_)

    @pytest.mark.asyncio
    async def test_refused_create_records_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        resp = await client.post(
            "/api/v1/admin/users",
            headers=_auth(admin_token),
            json={
                "email": "audit-refused@example.com",
                "first_name": "No",
                "last_name": "Way",
                "role": "super_admin",
            },
        )
        assert resp.status_code == 403
        rows = await db.exec(select(AuditLog).where(AuditLog.action == "user.created"))
        assert rows.all() == []

    @pytest.mark.asyncio
    async def test_update_records_role_and_active_changes_with_their_values(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        target = await _make_user(db, "audit-promote@example.com")

        resp = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=_auth(super_admin_token),
            json={"role": "admin", "is_active": False, "first_name": "Renamed"},
        )
        assert resp.status_code == 200

        [entry] = await _entries(db, "user.updated", target.id)
        assert entry.actor_user_id == super_admin_user.id
        assert entry.metadata_ == {
            "fields": ["first_name", "is_active", "role"],
            "role": {"from": "user", "to": "admin"},
            "is_active": {"from": True, "to": False},
        }

    @pytest.mark.asyncio
    async def test_update_resending_the_same_values_records_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        target = await _make_user(db, "audit-noop@example.com")

        resp = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=_auth(admin_token),
            json={"first_name": "Audit", "last_name": "Target", "is_active": True},
        )
        assert resp.status_code == 200
        assert await _entries(db, "user.updated", target.id) == []

    @pytest.mark.asyncio
    async def test_name_change_names_the_field_without_copying_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        target = await _make_user(db, "audit-rename@example.com")

        resp = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=_auth(admin_token),
            json={"last_name": "Different"},
        )
        assert resp.status_code == 200
        [entry] = await _entries(db, "user.updated", target.id)
        assert entry.metadata_ == {"fields": ["last_name"]}

    @pytest.mark.asyncio
    async def test_deactivate_records_once(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        target = await _make_user(db, "audit-deactivate@example.com")

        first = await client.delete(
            f"/api/v1/admin/users/{target.id}", headers=_auth(admin_token)
        )
        assert first.status_code == 200
        # Already inactive: nothing changes, so nothing is recorded again.
        second = await client.delete(
            f"/api/v1/admin/users/{target.id}", headers=_auth(admin_token)
        )
        assert second.status_code == 200

        [entry] = await _entries(db, "user.deactivated", target.id)
        assert entry.actor_user_id == admin_user.id

    @pytest.mark.asyncio
    async def test_hard_delete_names_the_user_it_removed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        target = await _make_user(db, "audit-harddelete@example.com")
        target_id = target.id

        resp = await client.post(
            f"/api/v1/admin/users/{target_id}/hard-delete",
            headers=_auth(super_admin_token),
        )
        assert resp.status_code == 200
        assert await db.get(User, target_id) is None

        [entry] = await _entries(db, "user.deleted", target_id)
        assert entry.actor_user_id == super_admin_user.id
        assert entry.metadata_ == {
            "email": "audit-harddelete@example.com",
            "role": "user",
        }

    @pytest.mark.asyncio
    async def test_password_reset_is_recorded_without_the_password(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        target = await _make_user(db, "audit-reset@example.com")

        resp = await client.post(
            f"/api/v1/admin/users/{target.id}/reset-password",
            headers=_auth(admin_token),
            json={"new_password": "Brand-new-pass-9!"},
        )
        assert resp.status_code == 204

        [entry] = await _entries(db, "user.password_reset", target.id)
        assert entry.actor_user_id == admin_user.id
        assert entry.metadata_ is None

    @pytest.mark.asyncio
    async def test_membership_changes_land_in_each_carriers_history(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        target = await _make_user(db, "audit-member@example.com")
        first = await _make_carrier(db, "Audit Carrier One")
        second = await _make_carrier(db, "Audit Carrier Two")
        first_id, second_id = first.id, second.id

        added = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers=_auth(admin_token),
            json={"client_ids": [first_id, second_id]},
        )
        assert added.status_code == 201
        memberships = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == target.id
            )
        )
        assert len(memberships.all()) == 2

        entries = await _entries(db, "user.carrier_membership_added", target.id)
        assert sorted(e.client_id for e in entries) == sorted([first_id, second_id])

        removed = await client.delete(
            f"/api/v1/admin/users/{target.id}/clients/{first_id}",
            headers=_auth(admin_token),
        )
        assert removed.status_code == 204
        [entry] = await _entries(db, "user.carrier_membership_removed", target.id)
        assert entry.client_id == first_id

    @pytest.mark.asyncio
    async def test_entry_reaches_the_admin_audit_log(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        target = await _make_user(db, "audit-viewer@example.com")
        await client.post(
            f"/api/v1/admin/users/{target.id}/reset-password",
            headers=_auth(super_admin_token),
            json={"new_password": "Viewer-pass-77!"},
        )

        resp = await client.get(
            "/api/v1/admin/audit-logs",
            headers=_auth(super_admin_token),
            params={"action": "user.password_reset"},
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert [(i["target_type"], i["target_id"]) for i in items] == [
            ("user", str(target.id))
        ]


class TestCarrierAccessChangesAreAudited:
    @pytest.mark.asyncio
    async def test_archive_names_who_lost_access(
        self, client: AsyncClient, db: AsyncSession
    ):
        owner = await _make_user(db, "audit-arch-owner@example.com")
        carrier = await _make_carrier(db, "Audit Archive")
        carrier_id = carrier.id
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/archive", headers=_auth(owner)
        )
        assert resp.status_code == 200

        [entry] = await _all_for(db, "carrier", carrier_id)
        assert entry.action == "carrier.archived"
        assert entry.actor_user_id == owner.id
        assert entry.client_id == carrier_id
        assert entry.metadata_ == {"deactivated_user_ids": [owner.id]}

    @pytest.mark.asyncio
    async def test_delete_is_recorded(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, "Audit Delete")
        carrier_id = carrier.id
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier_id}", headers=_auth(super_admin_token)
        )
        assert resp.status_code == 200

        [entry] = await _all_for(db, "carrier", carrier_id)
        assert entry.action == "carrier.deleted"
        assert entry.actor_user_id == super_admin_user.id
        assert entry.metadata_ == {"deactivated_user_ids": []}

    @pytest.mark.asyncio
    async def test_refused_archive_records_nothing(
        self, client: AsyncClient, db: AsyncSession
    ):
        outsider = await _make_user(db, "audit-arch-outsider@example.com")
        carrier = await _make_carrier(db, "Audit Not Yours")
        carrier_id = carrier.id
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/archive", headers=_auth(outsider)
        )
        assert resp.status_code == 403
        assert await _all_for(db, "carrier", carrier_id) == []

    @pytest.mark.asyncio
    async def test_ownership_transfer_names_both_owners(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, "audit-new-owner@example.com")
        carrier = await _make_carrier(db, "Audit Transfer")
        carrier_id = carrier.id
        await give_carrier_access(db, test_user, carrier)
        await assign_carrier_role(db, new_owner, carrier_id, "viewer", actor=test_user)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/transfer-ownership",
            json={"new_owner_user_id": new_owner.id},
            headers=_auth(test_user),
        )
        assert resp.status_code == 200

        [entry] = await _all_for(db, "carrier", carrier_id)
        assert entry.action == "carrier.ownership_transferred"
        assert entry.actor_user_id == test_user.id
        assert entry.metadata_ == {
            "previous_owner_id": test_user.id,
            "new_owner_id": new_owner.id,
        }
