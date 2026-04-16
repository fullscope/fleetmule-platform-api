"""Regression test for B1: NOT IN (scalar_subquery) explosion with multiple admins.

Prior to the fix, both list endpoints used .scalar_subquery() which raises
MultipleResultsFound at runtime when more than one super-admin exists.

This test seeds TWO super-admin users, hits both endpoints, and asserts 200
(not 500).
"""

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.rbac import Role
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.bootstrap.rbac_service import sync_user_role
from src.core.security import create_access_token, get_password_hash


async def _seed_legacy_roles(db: AsyncSession) -> None:
    """Seed the legacy ``roles`` table with one row per UserRole value."""
    from fleetmule_core.models.user import UserRole

    existing_result = await db.exec(select(Role.key))
    existing_keys: set[str] = set(existing_result.all())

    for role_value in UserRole:
        if role_value.value not in existing_keys:
            db.add(
                Role(
                    key=role_value.value,
                    name=role_value.value.replace("_", " ").title(),
                    description=f"Legacy role for {role_value.value}",
                    is_system=True,
                )
            )
    await db.commit()


class TestNoAdminCountExplosion:
    """B1 regression: multiple admins must not cause 500 on list endpoints."""

    @pytest_asyncio.fixture()
    async def _seed_roles(self, db: AsyncSession) -> None:
        """Ensure roles exist in DB."""
        await _seed_legacy_roles(db)

    @pytest_asyncio.fixture()
    async def two_super_admins(
        self, db: AsyncSession, _seed_roles: None
    ) -> tuple[User, User]:
        """Seed two super-admin users via the junction table."""
        sa1 = User(
            email="sa1_explosion@example.com",
            first_name="Super1",
            last_name="Admin",
            hashed_password=get_password_hash("pass1"),
            is_active=True,
        )
        sa2 = User(
            email="sa2_explosion@example.com",
            first_name="Super2",
            last_name="Admin",
            hashed_password=get_password_hash("pass2"),
            is_active=True,
        )
        db.add(sa1)
        db.add(sa2)
        await db.flush()
        await db.refresh(sa1)
        await db.refresh(sa2)

        # RBV2.7: set denormalized system role then sync junction table
        sa1.role = SystemRoleEnum.super_admin
        sa2.role = SystemRoleEnum.super_admin
        await db.flush()
        await sync_user_role(db, sa1.id, "super_admin")
        await sync_user_role(db, sa2.id, "super_admin")
        return sa1, sa2

    @pytest_asyncio.fixture()
    async def admin_caller(self, db: AsyncSession, _seed_roles: None) -> User:
        """An admin (non-super-admin) user used to call list endpoints."""
        admin = User(
            email="admin_caller_explosion@example.com",
            first_name="Admin",
            last_name="Caller",
            hashed_password=get_password_hash("adminpass"),
            is_active=True,
        )
        db.add(admin)
        await db.flush()
        await db.refresh(admin)
        # RBV2.7: set denormalized system role then sync junction table
        admin.role = SystemRoleEnum.admin
        await db.flush()
        await sync_user_role(db, admin.id, "admin")
        return admin

    @pytest_asyncio.fixture()
    async def client_with_members(
        self,
        db: AsyncSession,
        two_super_admins: tuple[User, User],
        admin_caller: User,
    ) -> Client:
        """A carrier with memberships for both super-admins and the admin caller."""
        carrier = Client(
            name="Explosion Test Carrier",
            usdot_number="99900001",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        for user in [*two_super_admins, admin_caller]:
            membership = UserClientMembership(
                user_id=user.id,
                client_id=carrier.id,
                access_scope="full",
            )
            db.add(membership)
        await db.flush()
        return carrier

    @pytest.mark.asyncio
    async def test_admin_list_users_with_two_super_admins_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        two_super_admins: tuple[User, User],
        admin_caller: User,
    ) -> None:
        """GET /api/v1/admin/users as admin with two super-admins must return 200.

        Regression for B1: NOT IN (scalar_subquery) would raise MultipleResultsFound
        at runtime when more than one super-admin row exists.
        """
        token = create_access_token(subject=admin_caller.id)
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, (
            f"Expected 200 with two super-admins, got {response.status_code}: "
            f"{response.text}"
        )
        data = response.json()
        # Super-admins should be excluded from admin's view
        result_emails = {u["email"] for u in data["items"]}
        assert "sa1_explosion@example.com" not in result_emails
        assert "sa2_explosion@example.com" not in result_emails
        # Verify exclusion count: 3 users seeded (2 super-admins + 1 admin_caller),
        # both super-admin rows must be excluded → exactly 1 item returned.
        assert len(data["items"]) == 1, (
            f"Expected 1 item (admin_caller only), got {len(data['items'])}: "
            f"{[u['email'] for u in data['items']]}"
        )

    @pytest.mark.asyncio
    async def test_client_users_list_with_two_admins_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        two_super_admins: tuple[User, User],
        admin_caller: User,
        client_with_members: Client,
    ) -> None:
        """GET /api/v1/clients/{id}/users/ with two admins must return 200.

        Regression for B1: NOT IN (scalar_subquery) would raise MultipleResultsFound
        at runtime when more than one admin row exists.
        """
        token = create_access_token(subject=admin_caller.id)
        response = await client.get(
            f"/api/v1/clients/{client_with_members.id}/users/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, (
            f"Expected 200 with two super-admins in client, got {response.status_code}: "
            f"{response.text}"
        )
        data = response.json()
        # Admin/super-admins should be excluded from the default list
        result_emails = {u["email"] for u in data["items"]}
        assert "sa1_explosion@example.com" not in result_emails
        assert "sa2_explosion@example.com" not in result_emails

    @pytest.mark.asyncio
    async def test_client_users_list_response_includes_roles_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_caller: User,
        client_with_members: Client,
        _seed_roles: None,
    ) -> None:
        """ClientUserRead response includes is_admin and roles junction fields."""
        # Add a recruiter to the client
        recruiter = User(
            email="recruiter_explosion@example.com",
            first_name="Rec",
            last_name="Test",
            hashed_password=get_password_hash("recpass"),
            is_active=True,
        )
        db.add(recruiter)
        await db.flush()
        await db.refresh(recruiter)
        # RBV2.7: recruiter is a carrier-tier role; system role stays 'user'.
        # sync_user_role with "recruiter" writes to the legacy junction table
        # which the ClientUserRead response reads for the "roles" field.
        await sync_user_role(db, recruiter.id, "recruiter")
        membership = UserClientMembership(
            user_id=recruiter.id,
            client_id=client_with_members.id,
            access_scope="full",
        )
        db.add(membership)
        await db.flush()

        token = create_access_token(subject=admin_caller.id)
        response = await client.get(
            f"/api/v1/clients/{client_with_members.id}/users/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        recruiter_item = next(
            (u for u in items if u["email"] == "recruiter_explosion@example.com"),
            None,
        )
        assert recruiter_item is not None
        assert "roles" in recruiter_item
        assert "is_admin" in recruiter_item
        assert recruiter_item["is_admin"] is False
        assert "recruiter" in recruiter_item["roles"]
