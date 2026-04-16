"""
Integration tests for User CRUD endpoints.
"""

import pytest
from fleetmule_core.models.user import User, UserRole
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


@pytest.mark.skip(
    reason="User list/create/delete endpoints are at /api/v1/admin/users, not /api/v1/users"
)
class TestUsersListEndpoint:
    """Test GET /api/v1/users endpoint (admin only)"""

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
                role=UserRole.manager,
                is_active=True,
            )
            await user.save(db)

        response = await client.get(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0

    @pytest.mark.asyncio
    async def test_list_users_as_non_admin(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that non-admins cannot list all users"""
        response = await client.get(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should be forbidden or not found
        assert response.status_code in [403, 404]


@pytest.mark.skip(
    reason="User list/create/delete endpoints are at /api/v1/admin/users, not /api/v1/users"
)
class TestUsersCreateEndpoint:
    """Test POST /api/v1/users endpoint"""

    @pytest.mark.asyncio
    async def test_create_user_as_admin(self, client: AsyncClient, admin_token: str):
        """Test that admins can create users"""
        response = await client.post(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newuser@example.com",
                "first_name": "New",
                "last_name": "User",
                "password": "SecurePassword123!",
                "role": "manager",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "newuser@example.com"
        assert data["first_name"] == "New"

    @pytest.mark.asyncio
    async def test_create_user_as_non_admin(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that non-admins cannot create users"""
        response = await client.post(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": "another@example.com",
                "first_name": "Another",
                "last_name": "User",
                "password": "Password123!",
                "role": "manager",
            },
        )

        # Should be forbidden
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_invalid_email(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating user with invalid email"""
        response = await client.post(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "not-an-email",
                "first_name": "Invalid",
                "last_name": "User",
                "password": "Password123!",
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_user_weak_password(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating user with weak password"""
        response = await client.post(
            "/api/v1/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "weak@example.com",
                "first_name": "Weak",
                "last_name": "Password",
                "password": "123",  # Too weak
            },
        )

        # Should fail validation
        assert response.status_code == 422


@pytest.mark.skip(
    reason="User list/create/delete endpoints are at /api/v1/admin/users, not /api/v1/users"
)
class TestUsersGetEndpoint:
    """Test GET /api/v1/users/{user_id} endpoint"""

    @pytest.mark.asyncio
    async def test_get_user_as_admin(
        self, client: AsyncClient, admin_user: User, admin_token: str, test_user: User
    ):
        """Test that admins can get any user"""
        response = await client.get(
            f"/api/v1/users/{test_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id
        assert data["email"] == test_user.email

    @pytest.mark.asyncio
    async def test_get_own_user_profile(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that users can get their own profile"""
        response = await client.get(
            f"/api/v1/users/{test_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id

    @pytest.mark.asyncio
    async def test_get_other_user_profile(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test that non-admin users cannot get other user profiles"""
        # Create another user
        other_user = User(
            email="otheruser@example.com",
            first_name="Other",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await other_user.save(db)

        response = await client.get(
            f"/api/v1/users/{other_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should be forbidden
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_get_non_existent_user(self, client: AsyncClient, admin_token: str):
        """Test getting non-existent user"""
        response = await client.get(
            "/api/v1/users/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


@pytest.mark.skip(
    reason="User update endpoints are at /api/v1/users/me (PATCH), not PUT"
)
class TestUsersUpdateEndpoint:
    """Test PUT/PATCH /api/v1/users/{user_id} endpoint"""

    @pytest.mark.asyncio
    async def test_update_own_user_profile(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that users can update their own profile"""
        response = await client.put(
            f"/api/v1/users/{test_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": test_user.email,
                "first_name": "UpdatedFirst",
                "last_name": "UpdatedLast",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "UpdatedFirst"

    @pytest.mark.asyncio
    async def test_update_other_user_as_non_admin(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test that non-admins cannot update other users"""
        # Create another user
        other_user = User(
            email="other@example.com",
            first_name="Other",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await other_user.save(db)

        response = await client.put(
            f"/api/v1/users/{other_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": "other@example.com",
                "first_name": "Hacked",
                "last_name": "User",
            },
        )

        # Should be forbidden
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_update_user_role_as_non_admin(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that non-admins cannot change roles"""
        response = await client.put(
            f"/api/v1/users/{test_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": test_user.email,
                "first_name": test_user.first_name,
                "last_name": test_user.last_name,
                "role": "admin",  # Try to elevate privilege
            },
        )

        # Should fail or ignore the role change
        assert response.status_code in [200, 403]
        if response.status_code == 200:
            data = response.json()
            # Verify role didn't change
            assert data["role"] == UserRole.manager.value


@pytest.mark.skip(
    reason="User delete endpoints are at /api/v1/admin/users, not /api/v1/users"
)
class TestUsersDeleteEndpoint:
    """Test DELETE /api/v1/users/{user_id} endpoint"""

    @pytest.mark.asyncio
    async def test_delete_user_as_admin(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """Test that admins can delete users"""
        # Create a user to delete
        user_to_delete = User(
            email="todelete@example.com",
            first_name="Delete",
            last_name="Me",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user_to_delete.save(db)
        user_id = user_to_delete.id

        response = await client.delete(
            f"/api/v1/users/{user_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

        # Verify user is deleted
        verify_response = await client.get(
            f"/api/v1/users/{user_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert verify_response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_user_as_non_admin(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test that non-admins cannot delete users"""
        # Create another user
        other_user = User(
            email="nodeleteme@example.com",
            first_name="No",
            last_name="Delete",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await other_user.save(db)

        response = await client.delete(
            f"/api/v1/users/{other_user.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should be forbidden
        assert response.status_code == 403
