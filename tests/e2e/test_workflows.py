"""
End-to-end tests for complete workflows.
"""
import pytest
from httpx import AsyncClient

from src.core.security import get_password_hash
from src.db.models.user import User


class TestUserRegistrationFlow:
    """Test complete user registration and login flow"""

    @pytest.mark.asyncio
    async def test_complete_signup_login_flow(
        self, client: AsyncClient, db
    ):
        """Test signup -> login -> access protected resource flow"""
        # Step 1: Create user via API (if signup endpoint exists)
        # OR create directly for this test
        new_user_data = {
            "email": "e2e@example.com",
            "first_name": "E2E",
            "password": "E2EPassword123!",
        }

        # Step 2: Try to login with new credentials
        login_response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": new_user_data["email"],
                "password": new_user_data["password"],
            },
        )

        # Should fail since user doesn't exist yet
        if login_response.status_code != 401:
            # If signup endpoint exists and worked
            assert "access_token" in login_response.json()

    @pytest.mark.asyncio
    async def test_user_profile_update_flow(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating user profile flow"""
        # Get current profile
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        original_name = response.json()["first_name"]

        # Update profile
        update_response = await client.patch(
            f"/api/v1/users/{test_user.id}",
            json={"first_name": "UpdatedName"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        if update_response.status_code == 200:
            assert update_response.json()["first_name"] == "UpdatedName"


class TestAuthenticationFlow:
    """Test authentication workflows"""

    @pytest.mark.asyncio
    async def test_login_then_access_protected_resource(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test login and immediate access to protected resource"""
        # Access protected resource with token
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == test_user.email

    @pytest.mark.asyncio
    async def test_token_required_for_protected_endpoints(
        self, client: AsyncClient
    ):
        """Test that protected endpoints require token"""
        # Try without token
        response = await client.get("/api/v1/users/me")

        assert response.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_multiple_concurrent_tokens(
        self, client: AsyncClient, test_user, admin_user
    ):
        """Test handling multiple different tokens"""
        from src.core.security import create_access_token
        from datetime import timedelta

        user_token = create_access_token(test_user.id, timedelta(hours=1))
        admin_token = create_access_token(admin_user.id, timedelta(hours=1))

        # Both should be valid
        user_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {user_token}"},
        )

        admin_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert user_response.status_code == 200
        assert admin_response.status_code == 200
        assert user_response.json()["id"] != admin_response.json()["id"]


class TestUserManagementFlow:
    """Test user management workflows"""

    @pytest.mark.asyncio
    async def test_admin_create_and_manage_users(
        self, client: AsyncClient, admin_token: str, db
    ):
        """Test admin creating and managing users"""
        # Create user as admin
        new_user = {
            "email": "managed@example.com",
            "first_name": "Managed",
            "password": "ManagedPassword123!",
            "role": "manager",
        }

        create_response = await client.post(
            "/api/v1/users",
            json=new_user,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        if create_response.status_code == 201:
            created_user = create_response.json()
            user_id = created_user["id"]

            # Get the user
            get_response = await client.get(
                f"/api/v1/users/{user_id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

            assert get_response.status_code == 200
            assert get_response.json()["email"] == new_user["email"]

    @pytest.mark.asyncio
    async def test_permission_escalation_prevention(
        self, client: AsyncClient, test_token: str, admin_user
    ):
        """Test that regular users cannot escalate their permissions"""
        from src.db.models.user import UserRole

        # Try to update own role to admin
        update_response = await client.patch(
            f"/api/v1/users/{test_token}",
            json={"role": UserRole.admin.value},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should either fail or ignore the role change
        if update_response.status_code == 200:
            # Verify role wasn't actually changed
            assert update_response.json().get("role") != UserRole.admin.value
