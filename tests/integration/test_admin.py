"""
Integration tests for admin endpoints (GET/POST/PATCH/DELETE /api/v1/admin/*).

Covers: user CRUD, role management, permission listing, and user-client
membership operations.  RBAC enforcement (admin vs super_admin escalation
rules, self-modification guards) is verified throughout.

Note: test_admin_role_restrictions.py covers escalation edge-cases in depth;
this file focuses on the happy-path flows and the access-control boundaries
that are not already covered there.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.manager,
    *,
    first_name: str = "Test",
    last_name: str = "User",
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name=first_name,
        last_name=last_name,
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _make_client(db: AsyncSession, name: str = "Test Carrier") -> Client:
    carrier = Client(
        name=name,
        usdot_number="9999999",
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


# ---------------------------------------------------------------------------
# TestAdminListUsers
# ---------------------------------------------------------------------------


class TestAdminListUsers:
    """GET /api/v1/admin/users"""

    @pytest.mark.asyncio
    async def test_list_users_as_admin_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list users and receives paginated results."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data

    @pytest.mark.asyncio
    async def test_list_users_as_super_admin_includes_super_admin_users(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin sees all users including super_admin rows."""
        another_super = await _make_user(
            db, "super2@example.com", SystemRoleEnum.super_admin
        )

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        returned_emails = [u["email"] for u in data["items"]]
        assert another_super.email in returned_emails
        returned_roles = [u["role"] for u in data["items"]]
        assert "super_admin" in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_as_admin_excludes_super_admin_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Admin must not see super_admin users."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        returned_roles = [u["role"] for u in data["items"]]
        assert "super_admin" not in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_non_admin_returns_403(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) gets 403."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_list_users_unauthenticated_returns_401(
        self,
        client: AsyncClient,
    ):
        """Unauthenticated request returns 401."""
        response = await client.get("/api/v1/admin/users")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_users_response_shape(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Each user item exposes expected fields including has_google_login."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) >= 1
        item = items[0]
        for field in (
            "id",
            "email",
            "first_name",
            "role",
            "is_active",
            "has_google_login",
        ):
            assert field in item, f"Field '{field}' missing from response"


# ---------------------------------------------------------------------------
# TestAdminCreateUser
# ---------------------------------------------------------------------------


class TestAdminCreateUser:
    """POST /api/v1/admin/users"""

    @pytest.mark.asyncio
    async def test_create_user_as_admin_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a user with a non-admin role."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newuser_create@example.com",
                "first_name": "New",
                "last_name": "User",
                "role": "manager",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newuser_create@example.com"
        assert data["role"] == "manager"
        assert data["has_google_login"] is False

    @pytest.mark.asyncio
    async def test_create_user_duplicate_email_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a user with an email that already exists returns 409."""
        await _make_user(db, "duplicate@example.com")

        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "duplicate@example.com",
                "first_name": "Dup",
                "last_name": "User",
                "role": "manager",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_user_admin_cannot_create_admin_role_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot create a user with the admin role."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "badrole@example.com",
                "first_name": "Bad",
                "last_name": "Role",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_super_admin_can_create_admin(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can create a user with the admin role."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "email": "newadmin_create@example.com",
                "first_name": "New",
                "last_name": "Admin",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "admin"

    @pytest.mark.asyncio
    async def test_create_user_non_admin_returns_403(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) cannot access create-user endpoint."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": "noauth@example.com",
                "first_name": "No",
                "last_name": "Auth",
                "role": "manager",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_without_password_generates_one(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting password causes the server to generate one (invite flow)."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "nopwd@example.com",
                "first_name": "No",
                "last_name": "Pwd",
                "role": "user",
            },
        )
        assert response.status_code == 200
        assert response.json()["email"] == "nopwd@example.com"


# ---------------------------------------------------------------------------
# TestAdminUpdateUser
# ---------------------------------------------------------------------------


class TestAdminUpdateUser:
    """PATCH /api/v1/admin/users/{user_id}"""

    @pytest.mark.asyncio
    async def test_update_user_name_as_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can update non-admin user's name."""
        target = await _make_user(db, "upd_name@example.com")

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Changed"},
        )
        assert response.status_code == 200
        assert response.json()["first_name"] == "Changed"

    @pytest.mark.asyncio
    async def test_update_user_deactivate_sets_is_active_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can deactivate a non-admin user via is_active=false."""
        target = await _make_user(db, "upd_deact@example.com")

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )
        assert response.status_code == 200
        assert response.json()["is_active"] is False

    @pytest.mark.asyncio
    async def test_admin_cannot_change_own_role_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot change their own role (self-promotion guard)."""
        response = await client.patch(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "manager"},
        )
        assert response.status_code == 403
        assert "own role" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_modify_other_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot modify another admin-level user."""
        other_admin = await _make_user(
            db, "other_admin_mod@example.com", SystemRoleEnum.admin
        )

        response = await client.patch(
            f"/api/v1/admin/users/{other_admin.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Hacked"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_cannot_deactivate_super_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Even super_admin cannot deactivate another super_admin."""
        other_super = await _make_user(
            db, "deact_super@example.com", SystemRoleEnum.super_admin
        )

        response = await client.patch(
            f"/api/v1/admin/users/{other_super.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"is_active": False},
        )
        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_update_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on a missing user returns 404."""
        response = await client.patch(
            "/api/v1/admin/users/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Ghost"},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAdminDeleteUser
# ---------------------------------------------------------------------------


class TestAdminDeleteUser:
    """DELETE /api/v1/admin/users/{user_id}  (soft delete)"""

    @pytest.mark.asyncio
    async def test_soft_delete_as_admin_deactivates_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Soft-delete deactivates the user and returns a message."""
        target = await _make_user(db, "softdel@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["message"] == "User deactivated"

        refreshed = await db.get(User, target.id)
        assert refreshed is not None
        assert refreshed.is_active is False

    @pytest.mark.asyncio
    async def test_cannot_delete_self_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot soft-delete themselves."""
        response = await client.delete(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "yourself" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_cannot_delete_super_admin_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Cannot soft-delete a super_admin user."""
        response = await client.delete(
            f"/api/v1/admin/users/{super_admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_non_admin_delete_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) cannot access the delete endpoint."""
        target = await _make_user(db, "nonadmin_del@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestAdminHardDelete
# ---------------------------------------------------------------------------


class TestAdminHardDelete:
    """POST /api/v1/admin/users/{user_id}/hard-delete"""

    @pytest.mark.asyncio
    async def test_hard_delete_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can permanently delete a non-admin user."""
        target = await _make_user(db, "hardel_ok@example.com")
        target_id = target.id

        response = await client.post(
            f"/api/v1/admin/users/{target_id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        assert "permanently deleted" in response.json()["message"]

        gone = await db.get(User, target_id)
        assert gone is None

    @pytest.mark.asyncio
    async def test_admin_cannot_hard_delete_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) gets 403 on hard-delete."""
        target = await _make_user(db, "hardel_noadm@example.com")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/hard-delete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "super admins" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_cannot_hard_delete_self_returns_403(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin cannot hard-delete themselves."""
        response = await client.post(
            f"/api/v1/admin/users/{super_admin_user.id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 403
        assert "yourself" in response.json()["detail"]


# ---------------------------------------------------------------------------
# TestAdminResetPassword
# ---------------------------------------------------------------------------


class TestAdminResetPassword:
    """POST /api/v1/admin/users/{user_id}/reset-password"""

    @pytest.mark.asyncio
    async def test_reset_password_as_admin_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can reset a non-admin user's password."""
        target = await _make_user(db, "resetpwd@example.com")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewSecurePassword123!"},
        )
        assert response.status_code == 204
        assert response.content == b""

    @pytest.mark.asyncio
    async def test_admin_cannot_reset_admin_password_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot reset another admin's password."""
        other_admin = await _make_user(
            db, "other_admin_pwd@example.com", SystemRoleEnum.admin
        )

        response = await client.post(
            f"/api/v1/admin/users/{other_admin.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewSecurePassword123!"},
        )
        assert response.status_code == 403
        assert "admin-level" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_super_admin_can_reset_any_password(
        self,
        client: AsyncClient,
        admin_user: User,
        super_admin_token: str,
        super_admin_user: User,
    ):
        """super_admin can reset an admin's password."""
        response = await client.post(
            f"/api/v1/admin/users/{admin_user.id}/reset-password",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"new_password": "NewSecurePassword123!"},
        )
        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_reset_password_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when target user does not exist."""
        response = await client.post(
            "/api/v1/admin/users/999999/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewSecurePassword123!"},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAdminRoles
# ---------------------------------------------------------------------------


class TestAdminRoles:
    """GET /api/v1/admin/roles, POST /api/v1/admin/roles"""

    @pytest.mark.asyncio
    async def test_list_roles_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list roles and each entry has expected fields."""
        response = await client.get(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        if data:
            role = data[0]
            for field in ("id", "key", "name", "is_system", "permissions"):
                assert field in role

    @pytest.mark.asyncio
    async def test_create_custom_role_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can create a custom role with no permissions."""
        response = await client.post(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "key": "custom_test_role",
                "name": "Custom Test Role",
                "description": "A role for testing",
                "permission_ids": [],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["key"] == "custom_test_role"
        assert data["is_system"] is False
        assert data["permissions"] == []

    @pytest.mark.asyncio
    async def test_create_role_as_admin_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """admin without system.roles.manage is denied role creation."""
        response = await client.post(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "key": "admin_cannot_create",
                "name": "Admin Cannot Create",
                "description": "Should be blocked",
                "permission_ids": [],
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_duplicate_role_key_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Creating a role with an existing key returns 409."""
        existing_role = Role(
            key="dup_role_key",
            name="Dup Role",
            description="Already exists",
            is_system=False,
        )
        await existing_role.save(db)

        response = await client.post(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "key": "dup_role_key",
                "name": "Duplicate",
                "description": "Conflicts",
                "permission_ids": [],
            },
        )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_role_with_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Creating a role with permission_ids links the permissions."""
        perm = Permission(
            key="custom.perm.create",
            name="Custom Perm Create",
            description="For role creation test",
            category="custom",
            is_active=True,
        )
        await perm.save(db)

        response = await client.post(
            "/api/v1/admin/roles",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "key": "role_with_perms",
                "name": "Role With Perms",
                "description": "Has permissions",
                "permission_ids": [perm.id],
            },
        )
        assert response.status_code == 200
        data = response.json()
        perm_keys = [p["key"] for p in data["permissions"]]
        assert "custom.perm.create" in perm_keys

    @pytest.mark.asyncio
    async def test_delete_system_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Attempting to delete a system role returns 403."""
        sys_role = Role(
            key="sys_role_del_test",
            name="System Role Del Test",
            description="Cannot be deleted",
            is_system=True,
        )
        await sys_role.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{sys_role.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 403
        assert "System roles" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_delete_custom_role_no_users_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting an empty custom role returns 204."""
        custom_role = Role(
            key="custom_empty_del",
            name="Custom Empty Del",
            description="Empty role",
            is_system=False,
        )
        await custom_role.save(db)
        role_id = custom_role.id

        response = await client.delete(
            f"/api/v1/admin/roles/{role_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 204

        gone = await db.get(Role, role_id)
        assert gone is None

    @pytest.mark.asyncio
    async def test_delete_role_with_users_assigned_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting a role that still has users assigned returns 409."""
        role = Role(
            key="role_in_use_del",
            name="Role In Use",
            description="Has user assigned",
            is_system=False,
        )
        await role.save(db)

        user_for_role = await _make_user(db, "role_user_del@example.com")
        assignment = UserRoleAssignment(user_id=user_for_role.id, role_id=role.id)
        await assignment.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{role.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 409
        assert "Cannot delete:" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_delete_role_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin without system.roles.manage cannot delete a role (Bug 1 fix)."""
        custom_role = Role(
            key="admin_del_blocked",
            name="Admin Del Blocked",
            description="Should not be deletable by admin",
            is_system=False,
        )
        await custom_role.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{custom_role.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestAdminUpdateRolePermissionsGate
# ---------------------------------------------------------------------------


class TestAdminUpdateRolePermissionsGate:
    """PUT /api/v1/admin/roles/{role_id}/permissions — permission gate tests."""

    @pytest.mark.asyncio
    async def test_update_role_permissions_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin without system.roles.manage cannot update role permissions (Bug 2 fix)."""
        custom_role = Role(
            key="admin_perm_update_blocked",
            name="Admin Perm Update Blocked",
            description="Should not be modifiable by admin",
            is_system=False,
        )
        await custom_role.save(db)

        response = await client.put(
            f"/api/v1/admin/roles/{custom_role.id}/permissions",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permission_ids": []},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestAdminPermissions
# ---------------------------------------------------------------------------


class TestAdminPermissions:
    """GET /api/v1/admin/permissions"""

    @pytest.mark.asyncio
    async def test_list_permissions_returns_200_grouped_by_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Permissions are returned as a dict keyed by category."""
        perm = Permission(
            key="grp.test.perm",
            name="Grouped Test Perm",
            description="For category grouping test",
            category="grp_category",
            is_active=True,
        )
        await perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)
        assert "grp_category" in data
        perm_keys = [p["key"] for p in data["grp_category"]]
        assert "grp.test.perm" in perm_keys

    @pytest.mark.asyncio
    async def test_list_permissions_excludes_inactive_by_default(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inactive permissions are hidden unless include_inactive=true."""
        inactive_perm = Permission(
            key="inactive.test.perm",
            name="Inactive Test Perm",
            description="Should be hidden by default",
            category="test_inactive",
            is_active=False,
        )
        await inactive_perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        all_keys = [p["key"] for perms in data.values() for p in perms]
        assert "inactive.test.perm" not in all_keys

    @pytest.mark.asyncio
    async def test_list_permissions_include_inactive_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """include_inactive=true returns both active and inactive permissions."""
        inactive_perm = Permission(
            key="inclall2.test.perm",
            name="InclAll2 Test Perm",
            description="Inactive but requested",
            category="test_inclall2",
            is_active=False,
        )
        await inactive_perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions?include_inactive=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        all_keys = [p["key"] for perms in data.values() for p in perms]
        assert "inclall2.test.perm" in all_keys

    @pytest.mark.asyncio
    async def test_list_permissions_non_admin_returns_403(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """Non-admin users cannot access the permissions endpoint."""
        response = await client.get(
            "/api/v1/admin/permissions",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestAdminUpdateRolePermissions
# ---------------------------------------------------------------------------


class TestAdminUpdateRolePermissions:
    """PUT /api/v1/admin/roles/{role_id}/permissions"""

    @pytest.mark.asyncio
    async def test_update_custom_role_permissions_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Updating permissions on a non-system role succeeds."""
        custom_role = Role(
            key="perm_update_role",
            name="Perm Update Role",
            description="For permission update test",
            is_system=False,
        )
        await custom_role.save(db)

        perm = Permission(
            key="perm.update.test",
            name="Perm Update Test",
            description="Permission for update test",
            category="test",
            is_active=True,
        )
        await perm.save(db)

        response = await client.put(
            f"/api/v1/admin/roles/{custom_role.id}/permissions",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"permission_ids": [perm.id]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == custom_role.id
        perm_keys = [p["key"] for p in data["permissions"]]
        assert "perm.update.test" in perm_keys

    @pytest.mark.asyncio
    async def test_update_system_role_permissions_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """System roles cannot have permissions modified."""
        sys_role = Role(
            key="sys_perm_guard_test",
            name="Sys Perm Guard Test",
            description="System role — immutable",
            is_system=True,
        )
        await sys_role.save(db)

        response = await client.put(
            f"/api/v1/admin/roles/{sys_role.id}/permissions",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"permission_ids": []},
        )
        assert response.status_code == 403
        assert "System roles" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_update_nonexistent_role_permissions_returns_404(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Returns 404 when role does not exist."""
        response = await client.put(
            "/api/v1/admin/roles/999999/permissions",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"permission_ids": []},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAdminUserClients
# ---------------------------------------------------------------------------


class TestAdminUserClients:
    """GET/POST/DELETE /api/v1/admin/users/{user_id}/clients"""

    @pytest.mark.asyncio
    async def test_list_user_clients_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list a user's client memberships."""
        target = await _make_user(db, "uclist@example.com")
        carrier = await _make_client(db, "UCList Carrier")

        membership = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["user_id"] == target.id

    @pytest.mark.asyncio
    async def test_list_user_clients_empty_for_new_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """New user with no memberships returns an empty list."""
        target = await _make_user(db, "ucempty@example.com")

        response = await client.get(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_assign_user_to_client_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can assign a user to a client, returns 201 with membership list."""
        target = await _make_user(db, "ucassign@example.com")
        carrier = await _make_client(db, "UCAssign Carrier")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [carrier.id], "access_scope": "full"},
        )
        assert response.status_code == 201
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["access_scope"] == "full"

    @pytest.mark.asyncio
    async def test_assign_user_to_nonexistent_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assigning to a client that does not exist returns 404."""
        target = await _make_user(db, "ucbadclient@example.com")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [999999], "access_scope": "full"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_assign_duplicate_membership_is_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assigning a user to a client they already belong to is idempotent."""
        target = await _make_user(db, "ucdup@example.com")
        carrier = await _make_client(db, "UCDup Carrier")

        existing = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await existing.save(db)

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [carrier.id], "access_scope": "full"},
        )
        assert response.status_code == 201
        data = response.json()
        # Should still be exactly one membership
        assert len(data) == 1

    @pytest.mark.asyncio
    async def test_remove_user_from_client_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can remove a user's membership from a client."""
        target = await _make_user(db, "ucremove@example.com")
        carrier = await _make_client(db, "UCRemove Carrier")

        membership = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}/clients/{carrier.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204
        assert response.content == b""

    @pytest.mark.asyncio
    async def test_remove_nonexistent_membership_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Removing a membership that does not exist returns 404."""
        target = await _make_user(db, "ucno_membership@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}/clients/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        assert "Membership not found" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_list_user_clients_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Listing clients for a non-existent user returns 404."""
        response = await client.get(
            "/api/v1/admin/users/999999/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
