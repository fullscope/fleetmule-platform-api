"""
Integration tests for authentication endpoints.
"""

from unittest.mock import patch

import pytest
import structlog
from fleetmule_core.models.user import User, UserRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core import security
from src.core.security import (
    create_access_token,
    email_fingerprint,
    get_password_hash,
)
from tests.conftest import requires_session_revocation_core


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    # The login limiter is module-level: without a reset, the logins in this
    # file add up to 429s that depend on test order.
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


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
        """Test login with inactive user account — must return 403."""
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

        # Inactive users must not receive a JWT — returns 403.
        assert response.status_code == 403
        assert response.json()["detail"] == "Account is inactive"

    @pytest.mark.asyncio
    async def test_login_account_without_password_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A Google-only account has no hash; that is a wrong password, not a 500."""
        google_only = User(
            email="google-only@example.com",
            first_name="Google",
            hashed_password=None,
            is_active=True,
        )
        await google_only.save(db)

        response = await client.post(
            "/api/v1/auth/login",
            data={"username": "google-only@example.com", "password": "anything1A"},
        )

        assert response.status_code == 401
        assert response.json()["detail"] == "Incorrect email or password"

    @pytest.mark.asyncio
    async def test_login_failure_logs_no_typed_email(
        self, client: AsyncClient, test_user: User
    ):
        """What was typed may be a password pasted into the wrong box."""
        typed = "Pasted-Secret-Value-9@example.com"
        with structlog.testing.capture_logs() as logs:
            response = await client.post(
                "/api/v1/auth/login",
                data={"username": typed, "password": "wrong_password"},
            )

        assert response.status_code == 401
        failures = [e for e in logs if e["event"] == "login_failed"]
        assert len(failures) == 1
        assert failures[0]["email_hash"] == email_fingerprint(typed)
        assert typed not in repr(logs)
        assert typed.lower() not in repr(logs)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("case", ["registered", "unknown", "no_hash", "service"])
    async def test_every_failed_login_spends_one_hash_check(
        self, client: AsyncClient, db: AsyncSession, test_user: User, case: str
    ):
        """Response time must not say whether an address is registered."""
        email = {
            "registered": test_user.email,
            "unknown": "nobody-here@example.com",
            "no_hash": "google-only-timing@example.com",
            "service": "service-timing@example.com",
        }[case]
        if case == "no_hash":
            await User(
                email=email, first_name="G", hashed_password=None, is_active=True
            ).save(db)
        if case == "service":
            # A service account with a password it must never sign in with.
            await User(
                email=email,
                first_name="S",
                hashed_password=get_password_hash("wrong_password"),
                is_active=True,
                is_service=True,
            ).save(db)

        with patch.object(
            security.password_hash, "verify", wraps=security.password_hash.verify
        ) as verify:
            response = await client.post(
                "/api/v1/auth/login",
                data={"username": email, "password": "wrong_password"},
            )

        assert response.status_code == 401
        assert verify.call_count == 1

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
    """``POST /auth/logout`` ends the session server-side (CASA 2.2.1)."""

    @pytest.mark.asyncio
    async def test_logout_answers_no_content(
        self, client: AsyncClient, test_token: str
    ):
        response = await client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 204

    @requires_session_revocation_core
    @pytest.mark.asyncio
    async def test_the_same_token_is_refused_after_logout(
        self, client: AsyncClient, test_token: str
    ):
        headers = {"Authorization": f"Bearer {test_token}"}
        assert (
            await client.get("/api/v1/users/me", headers=headers)
        ).status_code == 200

        logout = await client.post("/api/v1/auth/logout", headers=headers)

        assert logout.status_code == 204
        assert (
            await client.get("/api/v1/users/me", headers=headers)
        ).status_code == 401


class TestDeactivatedUserAccess:
    """
    Verify that once an admin deactivates a user, the victim's existing JWT
    token stops working on the very next request (instant revocation).

    The guard lives in `get_current_active_user` in src/api/deps.py and must
    raise HTTP 401 — not 400 — so the frontend's existing 401 interceptor
    clears the token and redirects to /login.
    """

    @pytest.mark.asyncio
    async def test_active_user_can_access_protected_endpoint(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Sanity: while active, the user can hit /users/me with their token."""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["id"] == test_user.id

    @pytest.mark.asyncio
    async def test_deactivated_user_is_rejected_with_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_token: str,
    ):
        """
        Full end-to-end: admin deactivates → victim's next request returns 401
        with detail 'Inactive user'. This is the contract the frontend relies on
        to kick the user out of the app immediately.
        """
        # 1. Baseline — victim can access their own data
        pre = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert pre.status_code == 200

        # 2. Admin deactivates the user via the soft-delete endpoint
        deactivate = await client.delete(
            f"/api/v1/admin/users/{test_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert deactivate.status_code == 200
        assert deactivate.json() == {"message": "User deactivated"}

        # 3. DB row reflects the change
        await db.refresh(test_user)
        assert test_user.is_active is False

        # 4. Victim's SAME token now returns 401 "Inactive user" on the next call
        post = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert post.status_code == 401
        assert post.json()["detail"] == "Inactive user"
        # WWW-Authenticate header tells the client this is an auth failure
        assert post.headers.get("www-authenticate") == "Bearer"

    @pytest.mark.asyncio
    async def test_deactivated_user_via_patch_is_also_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_token: str,
    ):
        """
        The PATCH /admin/users/{id} route with is_active=false must also take
        effect immediately — same contract as DELETE.
        """
        patch = await client.patch(
            f"/api/v1/admin/users/{test_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )
        assert patch.status_code == 200
        assert patch.json()["is_active"] is False

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 401
        assert response.json()["detail"] == "Inactive user"


class TestPasswordComplexity:
    """Weak passwords must be rejected on self-service and admin endpoints."""

    @pytest.mark.asyncio
    async def test_self_update_without_stored_password_is_400_not_500(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A Google-only user has no hash for current_password to match."""
        google_only = User(
            email="google-only-patch@example.com",
            first_name="Google",
            hashed_password=None,
            is_active=True,
        )
        await google_only.save(db)
        token = create_access_token(token_version=0, subject=google_only.id)

        response = await client.patch(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {token}"},
            json={"password": "NewPassw0rd", "current_password": "guess"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Incorrect current password"

    @pytest.mark.asyncio
    async def test_self_update_weak_password_rejected(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """PATCH /users/me with a weak new password → 400."""
        response = await client.patch(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "password": "weak",
                "current_password": "test_password_123",
            },
        )
        assert response.status_code == 400
        assert "8 characters" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_self_update_no_digit_rejected(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """PATCH /users/me with password missing a digit → 400."""
        response = await client.patch(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "password": "NoDigitsHere",
                "current_password": "test_password_123",
            },
        )
        assert response.status_code == 400
        assert "digit" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_reset_password_weak_rejected(
        self,
        client: AsyncClient,
        test_user: User,
        admin_token: str,
    ):
        """POST /admin/users/{id}/reset-password with weak password → 400."""
        response = await client.post(
            f"/api/v1/admin/users/{test_user.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "short"},
        )
        assert response.status_code == 400
        assert "8 characters" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_reset_password_strong_accepted(
        self,
        client: AsyncClient,
        test_user: User,
        admin_token: str,
    ):
        """POST /admin/users/{id}/reset-password with strong password → 200/204."""
        response = await client.post(
            f"/api/v1/admin/users/{test_user.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"new_password": "StrongP@ss1"},
        )
        assert response.status_code in (200, 204)
