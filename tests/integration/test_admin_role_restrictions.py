"""
Integration tests for role-based restrictions on admin user management endpoints.
"""

import pytest
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.services import user_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import get_password_hash


class TestAdminListUsersRoleFilter:
    """Test GET /api/v1/admin/users role-based filtering"""

    @pytest.mark.asyncio
    async def test_list_users_as_admin_excludes_super_admins(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Admin should not see super_admin users in the list"""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        returned_roles = [u["role"] for u in data["items"]]
        assert "super_admin" not in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_as_super_admin_includes_all_roles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
    ):
        """super_admin should see all users including other super_admins"""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        returned_roles = [u["role"] for u in data["items"]]
        # Both admin and super_admin should appear
        assert "super_admin" in returned_roles
        assert "admin" in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_as_admin_includes_manager_users(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin should still see non-admin users"""
        manager = User(
            email="manager_list@example.com",
            first_name="Manager",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        emails = [u["email"] for u in data["items"]]
        assert "manager_list@example.com" in emails


class TestAdminCreateUserRoleRestrictions:
    """Test POST /api/v1/admin/users role-based restrictions"""

    @pytest.mark.asyncio
    async def test_admin_cannot_create_super_admin_user(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot create a user with super_admin role"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newsuperadmin@example.com",
                "first_name": "New",
                "last_name": "SuperAdmin",
                "role": "super_admin",
                "password": "SecurePassword123!",
            },
        )

        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_create_admin_user(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot create a user with admin role"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newadmin@example.com",
                "first_name": "New",
                "last_name": "Admin",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )

        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_can_create_manager_user(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create users with non-admin roles"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newmanager@example.com",
                "first_name": "New",
                "last_name": "Manager",
                "role": "manager",
                "password": "SecurePassword123!",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newmanager@example.com"
        assert data["role"] == "manager"

    @pytest.mark.asyncio
    async def test_super_admin_can_create_admin_user(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can create users with admin role"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "email": "newadmin2@example.com",
                "first_name": "New",
                "last_name": "Admin2",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "admin"


class TestAdminUpdateUserRoleRestrictions:
    """Test PATCH /api/v1/admin/users/{user_id} role-based restrictions"""

    @pytest.mark.asyncio
    async def test_admin_cannot_update_another_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot update another admin user"""
        other_admin = User(
            email="otheradmin@example.com",
            first_name="Other",
            last_name="Admin",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        await other_admin.save(db)
        # DP.7b: add junction entry so endpoint recognises this user as admin.
        await user_service.assign_role(db, other_admin, "admin")

        response = await client.patch(
            f"/api/v1/admin/users/{other_admin.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Hacked"},
        )

        assert response.status_code == 403
        assert "admin-level" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_update_super_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Admin cannot update a super_admin user"""
        response = await client.patch(
            f"/api/v1/admin/users/{super_admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Hacked"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_can_update_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can update a manager/recruiter user"""
        manager = User(
            email="manager_update@example.com",
            first_name="Manager",
            last_name="Original",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{manager.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Updated"},
        )

        assert response.status_code == 200
        assert response.json()["first_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_admin_can_update_recruiter(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can update a recruiter user"""
        recruiter = User(
            email="recruiter_update@example.com",
            first_name="Recruiter",
            last_name="Original",
            hashed_password=get_password_hash("password123"),
            role=UserRole.recruiter,
            is_active=True,
        )
        await recruiter.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{recruiter.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"last_name": "Updated"},
        )

        assert response.status_code == 200
        assert response.json()["last_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_super_admin_can_update_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
    ):
        """super_admin can update an admin user"""
        response = await client.patch(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"first_name": "UpdatedBySuper"},
        )

        assert response.status_code == 200
        assert response.json()["first_name"] == "UpdatedBySuper"

    @pytest.mark.asyncio
    async def test_admin_cannot_promote_user_to_admin_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot promote a user to admin role"""
        manager = User(
            email="promote_test@example.com",
            first_name="Promote",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{manager.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "admin"},
        )

        assert response.status_code == 403
        assert "admin role" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_promote_user_to_super_admin_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot promote a user to super_admin role"""
        manager = User(
            email="promote_super_test@example.com",
            first_name="Promote",
            last_name="Super",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{manager.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "super_admin"},
        )

        assert response.status_code == 403
        assert "super_admin role" in response.json()["detail"]


class TestAdminResetPasswordRoleRestrictions:
    """Test POST /api/v1/admin/users/{user_id}/reset-password role-based restrictions"""

    @pytest.mark.asyncio
    async def test_admin_cannot_reset_another_admin_password(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot reset another admin's password"""
        other_admin = User(
            email="otheradmin_pw@example.com",
            first_name="Other",
            last_name="Admin",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        await other_admin.save(db)
        # DP.7b: add junction entry so endpoint recognises this user as admin.
        await user_service.assign_role(db, other_admin, "admin")

        response = await client.post(
            f"/api/v1/admin/users/{other_admin.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewPassword123!"},
        )

        assert response.status_code == 403
        assert "admin-level" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_reset_super_admin_password(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Admin cannot reset a super_admin's password"""
        response = await client.post(
            f"/api/v1/admin/users/{super_admin_user.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewPassword123!"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_can_reset_manager_password(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can reset a non-admin user's password"""
        manager = User(
            email="manager_pw@example.com",
            first_name="Manager",
            last_name="PW",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.post(
            f"/api/v1/admin/users/{manager.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "NewPassword123!"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_super_admin_can_reset_admin_password(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
    ):
        """super_admin can reset an admin's password"""
        response = await client.post(
            f"/api/v1/admin/users/{admin_user.id}/reset-password",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"new_password": "NewPassword123!"},
        )

        assert response.status_code == 204


class TestAdminDeleteUserRoleRestrictions:
    """Test DELETE /api/v1/admin/users/{user_id} role-based restrictions"""

    @pytest.mark.asyncio
    async def test_admin_cannot_deactivate_another_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot deactivate another admin user"""
        other_admin = User(
            email="otheradmin_del@example.com",
            first_name="Other",
            last_name="Admin",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        await other_admin.save(db)
        # DP.7b: add junction entry so endpoint recognises this user as admin.
        await user_service.assign_role(db, other_admin, "admin")

        response = await client.delete(
            f"/api/v1/admin/users/{other_admin.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
        assert "admin-level" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_can_deactivate_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can deactivate a manager user"""
        manager = User(
            email="manager_del@example.com",
            first_name="Manager",
            last_name="Del",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await manager.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{manager.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["message"] == "User deactivated"

    @pytest.mark.asyncio
    async def test_super_admin_can_deactivate_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can deactivate an admin user"""
        admin_to_deactivate = User(
            email="admin_todeactivate@example.com",
            first_name="Admin",
            last_name="Deactivate",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        await admin_to_deactivate.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{admin_to_deactivate.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["message"] == "User deactivated"


class TestHardDeleteUserEndpoint:
    """Test POST /api/v1/admin/users/{user_id}/hard-delete"""

    @pytest.mark.asyncio
    async def test_super_admin_can_hard_delete_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can permanently delete a manager user"""
        target = User(
            email="harddelete_manager@example.com",
            first_name="Hard",
            last_name="Delete",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await target.save(db)
        target_id = target.id

        response = await client.post(
            f"/api/v1/admin/users/{target_id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["message"] == "User permanently deleted"

        # Verify user no longer exists in the DB
        deleted_user = await db.get(User, target_id)
        assert deleted_user is None

    @pytest.mark.asyncio
    async def test_super_admin_can_hard_delete_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can permanently delete an admin user"""
        target = User(
            email="harddelete_admin@example.com",
            first_name="Hard",
            last_name="DeleteAdmin",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        await target.save(db)
        target_id = target.id

        response = await client.post(
            f"/api/v1/admin/users/{target_id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["message"] == "User permanently deleted"

    @pytest.mark.asyncio
    async def test_admin_cannot_hard_delete_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin cannot use the hard-delete endpoint"""
        target = User(
            email="harddelete_noadmin@example.com",
            first_name="No",
            last_name="HardDelete",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await target.save(db)

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/hard-delete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
        assert "super admins" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_unauthenticated_cannot_hard_delete(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """Unauthenticated request is rejected"""
        response = await client.post(
            f"/api/v1/admin/users/{test_user.id}/hard-delete",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_super_admin_cannot_hard_delete_themselves(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin cannot delete their own account"""
        response = await client.post(
            f"/api/v1/admin/users/{super_admin_user.id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 403
        assert "yourself" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_super_admin_cannot_hard_delete_another_super_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin cannot permanently delete another super_admin"""
        other_super = User(
            email="harddelete_super2@example.com",
            first_name="Other",
            last_name="Super",
            hashed_password=get_password_hash("password123"),
            role=UserRole.super_admin,
            is_active=True,
        )
        await other_super.save(db)
        # DP.7b: add junction entry so endpoint recognises this user as super_admin.
        await user_service.assign_role(db, other_super, "super_admin")

        response = await client.post(
            f"/api/v1/admin/users/{other_super.id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_hard_delete_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Returns 404 when user does not exist"""
        response = await client.post(
            "/api/v1/admin/users/999999/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 404
        assert "User not found" in response.json()["detail"]


class TestListPermissionsActiveFilter:
    """Test GET /api/v1/admin/permissions is_active filtering."""

    @pytest.mark.asyncio
    async def test_list_permissions_excludes_inactive_by_default(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Default call must not return permissions where is_active=False."""
        active_perm = Permission(
            key="filter.active",
            name="Filter Active",
            description="Active permission for filter test",
            category="test",
            is_active=True,
        )
        inactive_perm = Permission(
            key="filter.inactive",
            name="Filter Inactive",
            description="Inactive permission for filter test",
            category="test",
            is_active=False,
        )
        await active_perm.save(db)
        await inactive_perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        all_keys = [p["key"] for perms in data.values() for p in perms]
        assert "filter.active" in all_keys
        assert "filter.inactive" not in all_keys

    @pytest.mark.asyncio
    async def test_list_permissions_with_include_inactive_returns_all(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """?include_inactive=true must return both active and inactive permissions."""
        active_perm = Permission(
            key="inclall.active",
            name="InclAll Active",
            description="Active permission for inclall test",
            category="test",
            is_active=True,
        )
        inactive_perm = Permission(
            key="inclall.inactive",
            name="InclAll Inactive",
            description="Inactive permission for inclall test",
            category="test",
            is_active=False,
        )
        await active_perm.save(db)
        await inactive_perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions?include_inactive=true",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        all_keys = [p["key"] for perms in data.values() for p in perms]
        assert "inclall.active" in all_keys
        assert "inclall.inactive" in all_keys

    @pytest.mark.asyncio
    async def test_list_permissions_response_includes_is_active_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Each permission in the response must expose the is_active field."""
        perm = Permission(
            key="schema.check",
            name="Schema Check",
            description="Permission for schema field verification",
            category="test",
            is_active=True,
        )
        await perm.save(db)

        response = await client.get(
            "/api/v1/admin/permissions?include_inactive=true",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        all_perms = [p for perms in data.values() for p in perms]
        matched = [p for p in all_perms if p["key"] == "schema.check"]
        assert len(matched) == 1
        assert "is_active" in matched[0]
        assert matched[0]["is_active"] is True


class TestSystemRolePermissionMutationGuard:
    """Test PUT /api/v1/admin/roles/{role_id}/permissions system-role guard."""

    @pytest.mark.asyncio
    async def test_put_system_role_permissions_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Mutating permissions on a system role must return 403."""
        system_role = Role(
            key="super_admin_test",
            name="Super Admin Test",
            description="System role for guard test",
            is_system=True,
        )
        await system_role.save(db)

        response = await client.put(
            f"/api/v1/admin/roles/{system_role.id}/permissions",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"permission_ids": []},
        )

        assert response.status_code == 403
        assert "System roles" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_put_custom_role_permissions_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Mutating permissions on a non-system role must succeed."""
        custom_role = Role(
            key="custom_role_test",
            name="Custom Role Test",
            description="Non-system role for guard test",
            is_system=False,
        )
        await custom_role.save(db)

        perm = Permission(
            key="test.permission",
            name="Test Permission",
            description="A permission for guard tests",
            category="test",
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
        assert "test.permission" in perm_keys


class TestDeleteRoleEndpoint:
    """Test DELETE /api/v1/admin/roles/{role_id}"""

    @pytest.mark.asyncio
    async def test_delete_system_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Attempting to delete a system role must return 403."""
        system_role = Role(
            key="system_role_del_test",
            name="System Role Del Test",
            description="System role for delete guard test",
            is_system=True,
        )
        await system_role.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{system_role.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 403
        assert response.json()["detail"] == "System roles cannot be deleted"

    @pytest.mark.asyncio
    async def test_delete_custom_role_with_users_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting a custom role that still has user assignments must return 409."""
        custom_role = Role(
            key="custom_role_with_users",
            name="Custom Role With Users",
            description="Custom role for 409 test",
            is_system=False,
        )
        await custom_role.save(db)

        # Create a user and assign them to this role
        target_user = User(
            email="roleuser_409@example.com",
            first_name="Role",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await target_user.save(db)

        assignment = UserRoleAssignment(
            user_id=target_user.id,
            role_id=custom_role.id,
        )
        await assignment.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{custom_role.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert "Cannot delete:" in detail
        assert "1 user(s) still assigned this role" in detail

    @pytest.mark.asyncio
    async def test_delete_custom_role_without_users_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting a custom role with no user assignments must return 204 and clean up DB rows."""
        custom_role = Role(
            key="custom_role_no_users",
            name="Custom Role No Users",
            description="Custom role for 204 test",
            is_system=False,
        )
        await custom_role.save(db)
        role_id = custom_role.id

        # Add a permission row to verify it gets cleaned up
        perm = Permission(
            key="del.test.perm",
            name="Del Test Perm",
            description="Permission for delete role test",
            category="test",
            is_active=True,
        )
        await perm.save(db)
        rp = RolePermission(role_id=role_id, permission_id=perm.id)
        await rp.save(db)

        response = await client.delete(
            f"/api/v1/admin/roles/{role_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 204
        assert response.content == b""

        # Role should be gone
        deleted_role = await db.get(Role, role_id)
        assert deleted_role is None

        # RolePermission rows should also be gone
        result = await db.execute(
            select(RolePermission).where(RolePermission.role_id == role_id)
        )
        remaining_rps = result.scalars().all()
        assert len(remaining_rps) == 0

    @pytest.mark.asyncio
    async def test_delete_nonexistent_role_returns_404(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Attempting to delete a non-existent role must return 404."""
        response = await client.delete(
            "/api/v1/admin/roles/999999",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Role not found"
