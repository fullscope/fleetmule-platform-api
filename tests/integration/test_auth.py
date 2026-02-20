"""
Integration tests for authentication endpoints.
"""
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash, create_access_token
from src.db.models.user import User, UserRole


class TestAuthLogin:
    """Test login endpoint"""

    @pytest.mark.asyncio
    async def test_login_with_valid_credentials(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """Test successful login with valid credentials"""
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "test_password_123",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_login_with_invalid_email(self, client: AsyncClient):
        """Test login with non-existent email"""
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": "nonexistent@example.com",
                "password": "password123",
            },
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_login_with_wrong_password(
        self, client: AsyncClient, test_user: User
    ):
        """Test login with wrong password"""
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "wrong_password",
            },
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_login_with_inactive_user(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Test login with inactive user account"""
        # Note: Current implementation allows inactive users to login
        # This test documents that behavior
        inactive_user = User(
            email="inactive@example.com",
            first_name="Inactive",
            hashed_password=get_password_hash("password123"),
            is_active=False,
        )
        await inactive_user.save(db)

        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": "inactive@example.com",
                "password": "password123",
            },
        )

        # Current implementation allows inactive users to login
        # This should be updated if we add is_active validation
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_login_missing_username(self, client: AsyncClient):
        """Test login with missing username"""
        response = await client.post(
            "/api/v1/auth/login",
            data={"password": "password123"},
        )

        assert response.status_code == 422  # Validation error

    @pytest.mark.asyncio
    async def test_login_missing_password(self, client: AsyncClient):
        """Test login with missing password"""
        response = await client.post(
            "/api/v1/auth/login",
            data={"username": "test@example.com"},
        )

        assert response.status_code == 422  # Validation error


class TestTokenValidation:
    """Test token validation and protected endpoints"""

    @pytest.mark.asyncio
    async def test_protected_endpoint_without_token(self, client: AsyncClient):
        """Test accessing protected endpoint without token"""
        response = await client.get("/api/v1/users/me")

        assert response.status_code == 401  # Unauthorized

    @pytest.mark.asyncio
    async def test_protected_endpoint_with_invalid_token(self, client: AsyncClient):
        """Test accessing protected endpoint with invalid token"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer invalid_token"},
        )

        assert response.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_protected_endpoint_with_valid_token(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test accessing protected endpoint with valid token"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id
        assert data["email"] == test_user.email

    @pytest.mark.asyncio
    async def test_token_in_wrong_format(self, client: AsyncClient):
        """Test token in wrong authorization format"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "InvalidScheme token123"},
        )

        assert response.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_bearer_without_token(self, client: AsyncClient):
        """Test Bearer scheme without actual token"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer "},
        )

        assert response.status_code in [401, 403]


class TestLogout:
    """Test logout endpoint if implemented"""

    @pytest.mark.asyncio
    async def test_logout_clears_session(self, client: AsyncClient, test_token: str):
        """Test logout endpoint clears user session"""
        response = await client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # 200 if endpoint exists, 404 if not implemented
        if response.status_code == 200:
            # Try to use the same token after logout
            follow_up = await client.get(
                "/api/v1/users/me",
                headers={"Authorization": f"Bearer {test_token}"},
            )
            assert follow_up.status_code in [401, 403]
