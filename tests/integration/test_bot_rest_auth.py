"""Integration tests for A4: stateless bot → user REST auth bridge.

These tests verify that the bot identity headers (X-Bot-Api-Key,
X-Fleetmule-User-Id, X-Fleetmule-Surface) work as an alternative to JWT
bearer tokens on agent:* REST routes, enforcing all normal RBAC rules.

Three scenarios:
  (a) Valid bot headers + valid user → resolves user, RBAC passes.
  (b) Invalid / missing bot key → falls back to JWT or 403/401.
  (c) Valid bot headers but acted-as user lacks carrier membership → 403/404.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash
from src.settings import get_settings as _orig_get_settings

# ---------------------------------------------------------------------------
# Module-level bot key used across all test classes.
# Must be ≥ 32 characters to satisfy the SecretStr length check in settings.
# ---------------------------------------------------------------------------

TEST_BOT_KEY = "test-bot-api-key-32-bytes-minimum-x"
BOT_SURFACE = "web_chat"


# ---------------------------------------------------------------------------
# Autouse fixture: set BOT_API_KEY on the shared settings singleton for the
# duration of each test (mirrors the pattern used in test_admin_bot.py).
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _set_bot_api_key(test_settings):
    """Set BOT_API_KEY to TEST_BOT_KEY for every test in this module.

    Mutates the session-scoped ``test_settings`` object AND overrides
    get_settings in FastAPI's dependency system so that even if the lru_cache
    was cleared and repopulated (e.g. by unit tests that run earlier), the
    deps-layer always receives the correct test settings.

    Uses ``_orig_get_settings`` (captured at module import time, before
    ``mock_get_settings`` autouse fixture replaces the module attribute) as the
    FastAPI dependency override key, so FastAPI can match it against the
    ``SettingsDep = Depends(get_settings)`` annotation in deps.py.
    """
    from src.main import app

    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = SecretStr(TEST_BOT_KEY)

    # Also patch the currently-cached get_settings() return value in case the
    # lru_cache was cleared and repopulated by earlier tests (e.g. unit tests
    # that call get_settings.cache_clear()).  This ensures deps.py always sees
    # the test key regardless of which Settings object the lru_cache holds.
    current_cached = _orig_get_settings()
    current_cached_original = current_cached.BOT_API_KEY
    if current_cached is not test_settings:
        current_cached.BOT_API_KEY = SecretStr(TEST_BOT_KEY)

    # Belt-and-suspenders: also override via FastAPI dependency injection so
    # that SettingsDep resolves to test_settings no matter what.
    # Use _orig_get_settings (the real lru_cache function, captured at import
    # time before mock_get_settings replaces it) as the override key.
    app.dependency_overrides[_orig_get_settings] = lambda: test_settings

    yield

    # Restore
    test_settings.BOT_API_KEY = original
    if current_cached is not test_settings:
        current_cached.BOT_API_KEY = current_cached_original
    app.dependency_overrides.pop(_orig_get_settings, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, name: str = "Bot Auth Test Carrier"
) -> Client:
    carrier = Client(
        name=name,
        usdot_number="9191919",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    email: str = "botuser@example.com",
    role: SystemRoleEnum = SystemRoleEnum.manager,
) -> User:
    user = User(
        email=email,
        first_name="Bot",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _bot_headers(user_id: int, bot_key: str = TEST_BOT_KEY) -> dict:
    return {
        "X-Bot-Api-Key": bot_key,
        "X-Fleetmule-User-Id": str(user_id),
        "X-Fleetmule-Surface": BOT_SURFACE,
    }


# ---------------------------------------------------------------------------
# (a) Valid bot headers + carrier membership → 200
# ---------------------------------------------------------------------------


class TestBotRestAuthValidKey:
    """Bot headers with correct key resolve the user and pass RBAC."""

    async def test_bot_headers_list_drivers_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A bot request with valid headers can access an agent:* route."""
        carrier = await _make_carrier(db)
        user = await _make_user(db)

        # Give the user carrier membership + owner role
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers=_bot_headers(user.id),
        )
        # Expect 200 (empty driver list) — auth and RBAC passed
        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

    async def test_bot_headers_bind_auth_method_to_agents_rest(
        self,
        client: AsyncClient,
        db: AsyncSession,
        caplog,
    ):
        """Bot REST auth must log auth_method=agents_rest."""
        import logging

        carrier = await _make_carrier(db, "Bot Auth Log Test")
        user = await _make_user(db, "botlog@example.com")

        await auto_assign_carrier_owner(db, user=user, carrier=carrier)

        with caplog.at_level(logging.INFO):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/drivers/",
                headers=_bot_headers(user.id),
            )

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )
        # Confirm the structured log event was emitted
        log_events = [r.getMessage() for r in caplog.records]
        assert any(
            "agents_rest_auth_resolved" in e or "agents_rest" in e for e in log_events
        ) or any(
            "agents_rest_auth_resolved" in str(r.__dict__) for r in caplog.records
        ), "Expected agents_rest_auth_resolved log event"


# ---------------------------------------------------------------------------
# (b) Invalid / missing bot key → 403 or falls back to JWT error
# ---------------------------------------------------------------------------


class TestBotRestAuthInvalidKey:
    """Invalid bot API key must be rejected with 403."""

    async def test_wrong_bot_key_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Wrong X-Bot-Api-Key must return 403 Forbidden."""
        carrier = await _make_carrier(db, "Wrong Key Carrier")
        user = await _make_user(db, "wrongkey@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={
                "X-Bot-Api-Key": "wrong-key-that-is-definitely-not-correct",
                "X-Fleetmule-User-Id": str(user.id),
                "X-Fleetmule-Surface": BOT_SURFACE,
            },
        )
        assert response.status_code == 403, (
            f"Expected 403 for wrong bot key, got {response.status_code}: {response.text}"
        )

    async def test_non_ascii_bot_key_returns_403_not_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A bot key with a non-ASCII byte is a wrong key, not a server error.

        Header values arrive over ASGI decoded as latin-1, so any byte above
        0x7F reaches the check as a non-ASCII ``str``.  ``hmac.compare_digest``
        refuses to compare those and used to raise ``TypeError`` out of the
        dependency — a generic 500 for a request the route meant to turn away
        with 403.  httpx will not encode such a header from a ``str``, so this
        sends the raw bytes a hostile client would.
        """
        carrier = await _make_carrier(db, "Non-ASCII Key Carrier")
        user = await _make_user(db, "nonasciikey@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers=[
                (b"X-Bot-Api-Key", "wrong-key-caf\u00e9".encode()),
                (b"X-Fleetmule-User-Id", str(user.id).encode()),
                (b"X-Fleetmule-Surface", BOT_SURFACE.encode()),
            ],
        )
        assert response.status_code == 403, (
            f"Expected 403 for a non-ASCII bot key, got {response.status_code}: "
            f"{response.text}"
        )

    async def test_missing_bot_key_header_returns_401_without_jwt(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Request with user-id header but no API key → 401 (no JWT either)."""
        carrier = await _make_carrier(db, "No Key Carrier")
        user = await _make_user(db, "nokey@example.com")

        # Only X-Fleetmule-User-Id, no X-Bot-Api-Key — falls through to unauthenticated
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={
                "X-Fleetmule-User-Id": str(user.id),
                "X-Fleetmule-Surface": BOT_SURFACE,
            },
        )
        assert response.status_code == 401, (
            f"Expected 401 without API key, got {response.status_code}: {response.text}"
        )


# ---------------------------------------------------------------------------
# (c) Valid bot headers but no carrier membership → 403 / 404
# ---------------------------------------------------------------------------


class TestBotRestAuthRbacDenial:
    """RBAC is still enforced for bot-authenticated requests."""

    async def test_bot_user_without_carrier_membership_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Bot auth resolves user but RBAC denies access if no carrier membership."""
        carrier = await _make_carrier(db, "RBAC Denial Carrier")
        # User exists but has NO carrier membership and NO carrier role
        user = await _make_user(db, "noaccess@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers=_bot_headers(user.id),
        )
        # 403 (carrier permission denied) or 404 (carrier not found for user)
        assert response.status_code in (403, 404), (
            f"Expected 403 or 404 for user without carrier membership, "
            f"got {response.status_code}: {response.text}"
        )

    async def test_bot_user_with_membership_but_wrong_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Bot user with carrier membership but wrong role cannot create drivers."""
        carrier = await _make_carrier(db, "Wrong Perm Carrier")
        user = await _make_user(db, "wrongperm@example.com")

        # Create a carrier_owner actor to do the role assignment
        # (assign_carrier_role requires actor to have members.assign_role)
        owner = await _make_user(
            db, "owner_for_rbac_test@example.com", role=SystemRoleEnum.manager
        )
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)

        # Now assign VIEWER role to the test user using the owner as actor
        await assign_carrier_role(
            db, user=user, carrier_id=carrier.id, role_name="viewer", actor=owner
        )

        # POST /drivers/ requires drivers.create permission — viewer does not have it
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers=_bot_headers(user.id),
            json={
                "first_name": "Test",
                "last_name": "Driver",
                "status": "prospect",
                "driver_type": "company",
            },
        )
        assert response.status_code == 403, (
            f"Expected 403 for viewer creating driver via bot auth, "
            f"got {response.status_code}: {response.text}"
        )


# ---------------------------------------------------------------------------
# (f) Bot headers on a multipart body — how the agent uploads a file
# ---------------------------------------------------------------------------


class TestBotRestAuthWithMultipartBody:
    """Bot-key auth has to survive the request the agent actually sends.

    Every other case here carries a JSON body or none. File uploads are the
    one agent path that does not: the client drops its ``Content-Type:
    application/json`` header so httpx can set the multipart boundary
    instead. Auth reads headers and the endpoint reads the body, so the two
    are independent in principle — this pins that they are in practice,
    because the failure would appear only on upload routes.
    """

    async def test_bot_headers_authenticate_a_multipart_upload(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Reaching the endpoint's own 20-file cap proves auth passed first.

        A rejected key would have produced 401/403 before the body was
        looked at, and a mis-parsed body would not have counted 21 files.
        """
        carrier = await _make_carrier(db, "BOTUP001")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/bulk-intake",
            files=[
                ("files", (f"d{i}.pdf", b"%PDF-1.4 fake", "application/pdf"))
                for i in range(21)
            ],
            headers=_bot_headers(admin_user.id),
        )

        assert response.status_code == 400, response.text
        assert "20" in response.text

    async def test_wrong_bot_key_is_rejected_before_the_body_is_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A multipart body must not become a way past the key check."""
        carrier = await _make_carrier(db, "BOTUP002")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/bulk-intake",
            files=[("files", ("d.pdf", b"%PDF-1.4 fake", "application/pdf"))],
            headers=_bot_headers(
                admin_user.id, bot_key="wrong-key-wrong-key-wrong-key-xx"
            ),
        )

        assert response.status_code in (401, 403), response.text


class TestBotKeyAdminUnchangedByTheMfaGates:
    """The admin MFA gates judge bearer tokens only (ENG-1067).

    Molly's tools reach the API on the bot key as the user, and the platform-admin
    eSign tools are agent-tagged, so an admin keeps them on that path.
    """

    @pytest.mark.asyncio
    async def test_admin_reaches_a_platform_admin_agent_tool(
        self, client: AsyncClient, db: AsyncSession
    ):
        admin = await _make_user(
            db, email="botadmin@example.com", role=SystemRoleEnum.admin
        )
        response = await client.get(
            "/api/v1/esign/overlay-ai-config", headers=_bot_headers(admin.id)
        )
        assert response.status_code == 200
