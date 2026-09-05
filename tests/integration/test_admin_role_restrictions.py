"""
Integration tests for role-based restrictions on admin user management endpoints.
"""

import pytest
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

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
    async def test_list_users_role_param_filters_to_given_roles(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
        test_user: User,
    ):
        """``?role=`` is repeatable and restricts results to those roles."""
        response = await client.get(
            "/api/v1/admin/users",
            params=[("role", "admin"), ("role", "super_admin")],
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        returned_roles = {u["role"] for u in response.json()["items"]}
        assert returned_roles == {"admin", "super_admin"}

        # ``test_user`` fixture is a legacy ``manager``; the UI groups it with
        # ``user`` on the non-admin tab.
        response = await client.get(
            "/api/v1/admin/users",
            params=[("role", "user"), ("role", "manager")],
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        returned_roles = {u["role"] for u in response.json()["items"]}
        assert returned_roles == {"manager"}

    @pytest.mark.asyncio
    async def test_list_users_sortable_by_role_and_is_active(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
        test_user: User,
    ):
        """``role`` and ``is_active`` are accepted sort columns."""
        for sort_by in ("role", "is_active"):
            for sort_order in ("asc", "desc"):
                response = await client.get(
                    "/api/v1/admin/users",
                    params={"sort_by": sort_by, "sort_order": sort_order},
                    headers={"Authorization": f"Bearer {super_admin_token}"},
                )
                assert response.status_code == 200, (sort_by, sort_order)
                assert len(response.json()["items"]) >= 3

        # Ordering is actually applied: asc and desc disagree on the first row.
        asc = await client.get(
            "/api/v1/admin/users",
            params={"sort_by": "role", "sort_order": "asc"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        desc = await client.get(
            "/api/v1/admin/users",
            params={"sort_by": "role", "sort_order": "desc"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert asc.json()["items"][0]["role"] != desc.json()["items"][0]["role"]

    @pytest.mark.asyncio
    async def test_list_users_role_param_does_not_leak_super_admins_to_admin(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """An admin asking for role=super_admin still gets none back."""
        response = await client.get(
            "/api/v1/admin/users",
            params={"role": "super_admin"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["items"] == []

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
    async def test_admin_can_create_admin_user(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin may invite another admin (only super_admin is off-limits)."""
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

        assert response.status_code == 200
        assert response.json()["role"] == "admin"

    @pytest.mark.asyncio
    async def test_admin_can_create_non_admin_role_user(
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
                "role": "user",
                "password": "SecurePassword123!",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newmanager@example.com"
        assert data["role"] == "user"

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
        """Admin can update a non-admin peer (manager role)"""
        recruiter = User(
            email="recruiter_update@example.com",
            first_name="Recruiter",
            last_name="Original",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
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
