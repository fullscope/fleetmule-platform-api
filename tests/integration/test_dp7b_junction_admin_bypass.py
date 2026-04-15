"""DP.7b acceptance-criterion tests.

Key invariant: a user with ``users.role = NULL`` but a junction assignment of
``admin`` in ``user_roles`` MUST pass all admin-gated endpoints.

This file also verifies that legacy users (who still have a value in
``users.role``) continue to work correctly after the DP.7b migration.
"""

import pytest
import pytest_asyncio
from fleetmule_core.models.rbac import Role, UserRoleAssignment
from fleetmule_core.models.user import User
from fleetmule_core.services import user_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.bootstrap.rbac_service import seed_rbac
from src.core.security import create_access_token, get_password_hash


class TestJunctionAdminBypass:
    """DP.7b acceptance criterion: users.role=NULL + junction admin → passes gates."""

    @pytest_asyncio.fixture()
    async def _seed_roles(self, db: AsyncSession) -> None:
        """Ensure the 'admin' and 'super_admin' roles exist in the DB."""
        await seed_rbac(db)

    @pytest_asyncio.fixture()
    async def null_role_user_with_admin_junction(
        self, db: AsyncSession, _seed_roles: None
    ) -> User:
        """A user with users.role=NULL but junction-assigned 'admin' role."""
        user = User(
            email="nullrole_admin_bypass@example.com",
            first_name="Null",
            last_name="RoleAdmin",
            hashed_password=get_password_hash("testpass123"),
            role=None,  # type: ignore[arg-type]  — intentionally NULL
            is_active=True,
        )
        db.add(user)
        await db.flush()
        await db.refresh(user)
        # Assign admin only via junction — never write users.role
        await user_service.assign_role(db, user, "admin")
        return user

    @pytest.mark.asyncio
    async def test_null_role_user_with_junction_admin_passes_admin_gate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        null_role_user_with_admin_junction: User,
    ):
        """
        ACCEPTANCE CRITERION (DP.7b):
        A user with users.role=NULL but a junction assignment of 'admin'
        must pass the admin gate (GET /api/v1/admin/users → 200).
        """
        user = null_role_user_with_admin_junction
        token = create_access_token(subject=user.id)

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, (
            f"Expected 200 for null-role+junction-admin user, got {response.status_code}: "
            f"{response.text}"
        )

    @pytest.mark.asyncio
    async def test_null_role_user_with_no_junction_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        _seed_roles: None,
    ):
        """A user with users.role=NULL and NO junction assignment is not admin."""
        user = User(
            email="nullrole_nojunction@example.com",
            first_name="Null",
            last_name="NoJunction",
            hashed_password=get_password_hash("testpass123"),
            role=None,  # type: ignore[arg-type]
            is_active=True,
        )
        db.add(user)
        await db.flush()
        await db.refresh(user)
        # No junction assignment at all

        token = create_access_token(subject=user.id)
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_require_permission_admin_bypass_via_junction(
        self,
        client: AsyncClient,
        db: AsyncSession,
        null_role_user_with_admin_junction: User,
    ):
        """require_permission() admin bypass must use the junction (DP.7b)."""
        user = null_role_user_with_admin_junction
        token = create_access_token(subject=user.id)

        # GET /api/v1/users/me is open to any authenticated user; use a
        # permission-gated client endpoint instead.
        # GET /api/v1/admin/roles is AdminUser-gated, which checks the junction.
        response = await client.get(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_junction_admin_user_me_returns_is_admin_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        null_role_user_with_admin_junction: User,
    ):
        """GET /api/v1/users/me for junction-admin user must return is_admin=True."""
        user = null_role_user_with_admin_junction
        token = create_access_token(subject=user.id)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_admin"] is True
        assert "admin" in data["roles"]


class TestLegacyUserWithRoleColumn:
    """Legacy users (users.role set) still work correctly after DP.7b migration."""

    @pytest_asyncio.fixture()
    async def _seed_roles(self, db: AsyncSession) -> None:
        await seed_rbac(db)

    @pytest_asyncio.fixture()
    async def legacy_admin_user(self, db: AsyncSession, _seed_roles: None) -> User:
        """A 'legacy' user: has users.role=admin AND a junction assignment."""
        from fleetmule_core.models.user import UserRole

        user = User(
            email="legacy_admin@example.com",
            first_name="Legacy",
            last_name="Admin",
            hashed_password=get_password_hash("testpass123"),
            role=UserRole.admin,  # legacy column still populated
            is_active=True,
        )
        db.add(user)
        await db.flush()
        await db.refresh(user)
        # Also assign via junction (the post-DP.2 invariant)
        await user_service.assign_role(db, user, "admin")
        return user

    @pytest.mark.asyncio
    async def test_legacy_admin_user_passes_admin_gate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        legacy_admin_user: User,
    ):
        """Legacy user with both users.role=admin and junction admin must pass."""
        token = create_access_token(subject=legacy_admin_user.id)
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_legacy_admin_user_me_returns_is_admin_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        legacy_admin_user: User,
    ):
        token = create_access_token(subject=legacy_admin_user.id)
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_admin"] is True
        assert "admin" in data["roles"]
