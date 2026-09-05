"""
Integration tests for User CRUD endpoints.
"""

import pytest
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash


class TestUsersGetMeEndpoint:
    """Test GET /api/v1/users/me endpoint"""

    @pytest.mark.asyncio
    async def test_get_current_user_success(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test getting current user profile"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id
        assert data["email"] == test_user.email
        assert data["first_name"] == test_user.first_name
        # App-wide feature flags are surfaced so the web client can hide disabled
        # feature surfaces. The test env force-enables the subscription feature.
        assert data["feature_flags"] == {"subscription_enabled": True}

    @pytest.mark.asyncio
    async def test_get_current_user_no_auth(self, client: AsyncClient):
        """Test getting current user without authentication"""
        response = await client.get("/api/v1/users/me")

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_current_user_invalid_token(self, client: AsyncClient):
        """Test getting current user with invalid token"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer invalid_token_xyz"},
        )

        assert response.status_code in [401, 403]


class TestUsersListEndpoint:
    """Test GET /api/v1/admin/users endpoint (admin only)"""

    @pytest.mark.asyncio
    async def test_list_users_as_admin(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test that admins can list all users"""
        # Create some test users
        for i in range(2):
            user = User(
                email=f"listuser{i}@example.com",
                first_name=f"List{i}",
                last_name="User",
                hashed_password=get_password_hash("password123"),
                role=SystemRoleEnum.manager,
                is_active=True,
            )
            await user.save(db)

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert isinstance(data["items"], list)
        assert len(data["items"]) > 0

    @pytest.mark.asyncio
    async def test_list_users_as_non_admin(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that non-admins cannot list all users"""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


class TestUsersCreateEndpoint:
    """Test POST /api/v1/admin/users endpoint"""

    @pytest.mark.asyncio
    async def test_create_user_as_admin(self, client: AsyncClient, admin_token: str):
        """Test that admins can create users"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newuser@example.com",
                "first_name": "New",
                "last_name": "User",
                "password": "SecurePassword123!",
                "role": "user",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newuser@example.com"
        assert data["first_name"] == "New"

    @pytest.mark.asyncio
    async def test_create_user_as_non_admin(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that non-admins cannot create users"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": "another@example.com",
                "first_name": "Another",
                "last_name": "User",
                "password": "Password123!",
                "role": "user",
            },
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_missing_required_fields_returns_422(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating user without required fields returns 422"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Invalid",
                "last_name": "User",
                # missing email and role
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_user_weak_password(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating user with weak password returns 400"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "weak@example.com",
                "first_name": "Weak",
                "last_name": "Password",
                "password": "123",
                "role": "user",
            },
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_create_user_duplicate_email_returns_409(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """Test creating user with already existing email returns 409"""
        existing = User(
            email="dupe@example.com",
            first_name="Existing",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await existing.save(db)

        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "dupe@example.com",
                "first_name": "Dupe",
                "last_name": "User",
                "password": "SecurePassword123!",
                "role": "user",
            },
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_admin_user_as_admin_returns_200(
        self, client: AsyncClient, admin_token: str
    ):
        """Admin can create another admin (super_admin remains reserved)."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newadmin@example.com",
                "first_name": "New",
                "last_name": "Admin",
                "password": "SecurePassword123!",
                "role": "admin",
            },
        )

        assert response.status_code == 200
        assert response.json()["role"] == "admin"

    @pytest.mark.asyncio
    async def test_create_super_admin_user_as_admin_returns_403(
        self, client: AsyncClient, admin_token: str
    ):
        """Admin cannot create a super_admin user"""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newsuper@example.com",
                "first_name": "New",
                "last_name": "Super",
                "password": "SecurePassword123!",
                "role": "super_admin",
            },
        )

        assert response.status_code == 403


class TestUsersUpdateEndpoint:
    """Test PATCH /api/v1/admin/users/{user_id} endpoint"""

    @pytest.mark.asyncio
    async def test_update_user_as_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Test that admins can update a regular user's profile fields"""
        target = User(
            email="updateme@example.com",
            first_name="Update",
            last_name="Me",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await target.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "UpdatedFirst", "last_name": "UpdatedLast"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "UpdatedFirst"
        assert data["last_name"] == "UpdatedLast"

    @pytest.mark.asyncio
    async def test_update_nonexistent_user_returns_404(
        self, client: AsyncClient, admin_token: str
    ):
        """Test updating a user that does not exist returns 404"""
        response = await client.patch(
            "/api/v1/admin/users/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Ghost"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_as_non_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Test that non-admins cannot patch other users"""
        other = User(
            email="other@example.com",
            first_name="Other",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await other.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{other.id}",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"first_name": "Hacked"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_cannot_change_own_role_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Test that admin cannot change their own role"""
        response = await client.patch(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "user"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_update_user_deactivate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_token: str,
    ):
        """Test that admin can deactivate a regular user"""
        target = User(
            email="deactivateme@example.com",
            first_name="Deactivate",
            last_name="Me",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await target.save(db)

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_active"] is False


class TestUsersDeleteEndpoint:
    """Test DELETE /api/v1/admin/users/{user_id} endpoint"""

    @pytest.mark.asyncio
    async def test_delete_user_as_admin(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """Test that admins can soft-delete (deactivate) regular users"""
        user_to_delete = User(
            email="todelete@example.com",
            first_name="Delete",
            last_name="Me",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await user_to_delete.save(db)
        user_id = user_to_delete.id

        response = await client.delete(
            f"/api/v1/admin/users/{user_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == {"message": "User deactivated"}

    @pytest.mark.asyncio
    async def test_delete_user_as_non_admin_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test that non-admins cannot delete users"""
        other_user = User(
            email="nodeleteme@example.com",
            first_name="No",
            last_name="Delete",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await other_user.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{other_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_self_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Test that admin cannot delete themselves"""
        response = await client.delete(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_as_super_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_token: str,
    ):
        """Test that super_admin can delete a regular user"""
        target = User(
            email="sa_deletes_me@example.com",
            first_name="SA",
            last_name="Target",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await target.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == {"message": "User deactivated"}

    @pytest.mark.asyncio
    async def test_delete_super_admin_returns_403(
        self,
        client: AsyncClient,
        admin_token: str,
        super_admin_user: User,
    ):
        """Test that admin cannot delete a super_admin user"""
        response = await client.delete(
            f"/api/v1/admin/users/{super_admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
