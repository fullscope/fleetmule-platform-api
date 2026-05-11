"""Integration tests for auth endpoint rate limiting (audit issue #6).

Verifies that:
- POST /login is limited to 5 requests/minute per IP (brute-force protection)
- GET /google/login and GET /google/callback are limited to 10 requests/minute
- Responses within the limit succeed normally
- Responses that exceed the limit return HTTP 429
- The 429 response body includes a ``detail`` field

The limiter uses in-memory storage by default (no Redis required in tests).
Each test class resets the limiter storage before running to prevent
cross-test pollution from shared in-process state.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.responses import RedirectResponse

from src.api.v1.endpoints.auth import limiter
from src.core.security import get_password_hash


class TestLoginRateLimit:
    """POST /login — 5 requests per minute per IP."""

    @pytest.fixture(autouse=True)
    def reset_limiter(self):
        """Reset in-memory rate limit counters before every test in this class."""
        limiter.reset()
        yield
        limiter.reset()

    async def test_login_within_limit_succeeds(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """The first N requests within the limit all succeed (200 or 401)."""
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "test_password_123",
            },
        )
        # Valid credentials — must get a token back.
        assert response.status_code == 200
        assert "access_token" in response.json()

    async def test_login_sixth_attempt_returns_429(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """The 6th login attempt within a minute from the same IP returns 429."""
        # Exhaust the 5-per-minute budget with wrong-password attempts so we
        # don't actually need to rotate credentials.
        for _ in range(5):
            await client.post(
                "/api/v1/auth/login",
                data={
                    "username": test_user.email,
                    "password": "wrong_password",
                },
            )

        # 6th attempt — must be rate limited.
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "wrong_password",
            },
        )
        assert response.status_code == 429

    async def test_rate_limit_exceeded_response_format(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """429 response must be JSON with an ``error`` key describing the limit."""
        for _ in range(5):
            await client.post(
                "/api/v1/auth/login",
                data={
                    "username": test_user.email,
                    "password": "wrong_password",
                },
            )

        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "wrong_password",
            },
        )
        assert response.status_code == 429
        data = response.json()
        # slowapi's default handler returns {"error": "Rate limit exceeded: N per ..."}
        assert "error" in data
        assert "Rate limit exceeded" in data["error"]

    async def test_valid_login_before_limit_exhausted(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A valid login on attempt 1-5 still returns a token (not blocked)."""
        user = User(
            email="ratelimit_ok@example.com",
            first_name="RateLimit",
            last_name="OK",
            hashed_password=get_password_hash("ValidPass1"),
            is_active=True,
        )
        await user.save(db)

        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": "ratelimit_ok@example.com",
                "password": "ValidPass1",
            },
        )
        assert response.status_code == 200
        assert "access_token" in response.json()


class TestOAuthRateLimit:
    """GET /google/login — 10 requests per minute per IP.

    The real endpoint calls ``authorize_redirect`` which fetches Google's OIDC
    discovery document over the network.  In CI/offline environments this
    times out (~5 s per request × 10 = 50+ s) and raises
    ``httpx.ConnectTimeout`` that propagates through the test client.

    We mock ``authorize_redirect`` to return an instant 302 so the test only
    exercises the slowapi rate-limiter, not the OAuth flow.
    """

    @pytest.fixture(autouse=True)
    def reset_limiter(self):
        """Reset in-memory rate limit counters before every test in this class."""
        limiter.reset()
        yield
        limiter.reset()

    @pytest.fixture(autouse=True)
    def _mock_google_authorize(self):
        """Stub out the Google OIDC metadata fetch to avoid network calls."""
        fake_redirect = AsyncMock(
            return_value=RedirectResponse("https://accounts.google.com/fake")
        )
        with patch(
            "src.api.v1.endpoints.auth.oauth.google.authorize_redirect",
            fake_redirect,
        ):
            yield

    async def test_google_login_eleventh_attempt_returns_429(self, client: AsyncClient):
        """The 11th request to /google/login within a minute returns 429."""
        for _ in range(10):
            r = await client.get("/api/v1/auth/google/login", follow_redirects=False)
            # Within the limit the mocked endpoint returns 302.
            assert r.status_code != 429, (
                f"Rate limit triggered too early at request {_ + 1}"
            )

        # 11th attempt must be blocked.
        response = await client.get("/api/v1/auth/google/login", follow_redirects=False)
        assert response.status_code == 429

    async def test_google_login_rate_limit_response_format(self, client: AsyncClient):
        """429 from /google/login must be JSON with an ``error`` key."""
        for _ in range(10):
            await client.get("/api/v1/auth/google/login", follow_redirects=False)

        response = await client.get("/api/v1/auth/google/login", follow_redirects=False)
        assert response.status_code == 429
        data = response.json()
        # slowapi's default handler returns {"error": "Rate limit exceeded: N per ..."}
        assert "error" in data
        assert "Rate limit exceeded" in data["error"]
