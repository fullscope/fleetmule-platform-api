"""Integration tests for the Telegram token exchange endpoint.

Endpoint under test:
  POST /api/v1/auth/telegram-token

Authentication: shared bot API key via X-Bot-Api-Key header.
Returns a platform JWT for the user linked to the given Telegram chat ID.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash

_URL = "/api/v1/auth/telegram-token"
_TEST_BOT_API_KEY = "test-telegram-bot-api-key-abcdefgh"
_TEST_CHAT_ID = "987654321"


# ---------------------------------------------------------------------------
# Module-scoped BOT_API_KEY fixture
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def set_bot_api_key(test_settings):
    """Pin BOT_API_KEY to a known value for every test in this module."""
    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = SecretStr(_TEST_BOT_API_KEY)
    yield
    test_settings.BOT_API_KEY = original


# ---------------------------------------------------------------------------
# Helper fixture — user with telegram_chat_id
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def telegram_user(db: AsyncSession) -> User:
    """Create an active user with telegram_chat_id set."""
    user = User(
        email="tg_user@example.com",
        first_name="Telegram",
        last_name="User",
        hashed_password=get_password_hash("TelegramPass1"),
        role=SystemRoleEnum.user,
        is_active=True,
        telegram_chat_id=_TEST_CHAT_ID,
    )
    await user.save(db)
    return user


@pytest_asyncio.fixture
async def inactive_telegram_user(db: AsyncSession) -> User:
    """Create an *inactive* user with telegram_chat_id set."""
    user = User(
        email="tg_inactive@example.com",
        first_name="Inactive",
        last_name="TgUser",
        hashed_password=get_password_hash("TelegramPass1"),
        role=SystemRoleEnum.user,
        is_active=False,
        telegram_chat_id="111222333",
    )
    await user.save(db)
    return user


# ---------------------------------------------------------------------------
# TestTelegramToken
# ---------------------------------------------------------------------------


class TestTelegramToken:
    """Tests for POST /api/v1/auth/telegram-token."""

    @pytest.mark.asyncio
    async def test_valid_token_exchange(
        self, client: AsyncClient, db: AsyncSession, telegram_user: User
    ):
        """Valid bot API key + linked telegram_chat_id → 200 + JWT."""
        response = await client.post(
            _URL,
            json={"telegram_chat_id": _TEST_CHAT_ID},
            headers={"X-Bot-Api-Key": _TEST_BOT_API_KEY},
        )

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert isinstance(data["access_token"], str)
        assert len(data["access_token"]) > 0

    @pytest.mark.asyncio
    async def test_missing_bot_api_key_returns_403(
        self, client: AsyncClient, db: AsyncSession, telegram_user: User
    ):
        """No X-Bot-Api-Key header → 403."""
        response = await client.post(
            _URL,
            json={"telegram_chat_id": _TEST_CHAT_ID},
        )

        assert response.status_code == 403
        assert "bot api key" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_wrong_bot_api_key_returns_403(
        self, client: AsyncClient, db: AsyncSession, telegram_user: User
    ):
        """Invalid X-Bot-Api-Key → 403."""
        response = await client.post(
            _URL,
            json={"telegram_chat_id": _TEST_CHAT_ID},
            headers={"X-Bot-Api-Key": "totally-wrong-key"},
        )

        assert response.status_code == 403
        assert "bot api key" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_unknown_telegram_chat_id_returns_404(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Valid key but no user with this chat_id → 404."""
        response = await client.post(
            _URL,
            json={"telegram_chat_id": "000000000"},
            headers={"X-Bot-Api-Key": _TEST_BOT_API_KEY},
        )

        assert response.status_code == 404
        assert "telegram" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_inactive_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        inactive_telegram_user: User,
    ):
        """User exists but is_active=False → 403."""
        response = await client.post(
            _URL,
            json={"telegram_chat_id": inactive_telegram_user.telegram_chat_id},
            headers={"X-Bot-Api-Key": _TEST_BOT_API_KEY},
        )

        assert response.status_code == 403
        assert "inactive" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_relinked_account_signs_in_despite_a_dead_duplicate(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An account linked, deactivated and linked again must still sign in.

        ``users.telegram_chat_id`` has no unique constraint, so both rows match.
        The dead one is created first on purpose: reading whichever row came
        back first refuses the live account as inactive.
        """
        chat_id = "555444333"
        dead = User(
            email="tg_dead@example.com",
            first_name="Dead",
            last_name="Link",
            hashed_password=get_password_hash("TelegramPass1"),
            role=SystemRoleEnum.user,
            is_active=False,
            telegram_chat_id=chat_id,
        )
        await dead.save(db)
        live = User(
            email="tg_live@example.com",
            first_name="Live",
            last_name="Link",
            hashed_password=get_password_hash("TelegramPass1"),
            role=SystemRoleEnum.user,
            is_active=True,
            telegram_chat_id=chat_id,
        )
        await live.save(db)

        response = await client.post(
            _URL,
            json={"telegram_chat_id": chat_id},
            headers={"X-Bot-Api-Key": _TEST_BOT_API_KEY},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_returned_jwt_is_valid(
        self, client: AsyncClient, db: AsyncSession, telegram_user: User
    ):
        """The returned JWT can be decoded and contains the user's ID as 'sub'."""
        import jwt as pyjwt

        from src.settings import get_settings

        response = await client.post(
            _URL,
            json={"telegram_chat_id": _TEST_CHAT_ID},
            headers={"X-Bot-Api-Key": _TEST_BOT_API_KEY},
        )

        assert response.status_code == 200
        token = response.json()["access_token"]

        settings = get_settings()
        secret = settings.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        payload = pyjwt.decode(token, secret, algorithms=[settings.ALGORITHM])
        assert payload["sub"] == str(telegram_user.id)
        assert payload["type"] == "access"
