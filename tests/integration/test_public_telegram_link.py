"""
Integration tests for Telegram link endpoints using a large (> INT32) chat ID.

Regression test for:
  asyncpg.DataError: invalid input for query argument $2: 7173121472
  (value out of int32 range)

Endpoints covered:
  POST /api/v1/public/apply/{token}/telegram/link

``GET /api/v1/public/telegram/session/{telegram_chat_id}`` was the read side
of that link until it was removed for handing the application token to anyone
naming a chat id (ENG-840).  The attack it allowed is pinned below; that no
public route is keyed on a guessable value again is pinned in
``tests/unit/test_public_routes_are_keyed.py``.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.driver_application import DriverApplication
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# A real-world Telegram chat ID that overflows INT32 (max 2,147,483,647).
BIGINT_CHAT_ID = 7173121472


async def _make_client_and_driver(db: AsyncSession) -> tuple[Client, Driver]:
    """Create a minimal Client and Driver suitable for public apply endpoints."""
    test_client = Client(
        name="TG Bigint Test Co",
        usdot_number="8801234",
        driver_count=1,
        vehicle_count=0,
    )
    await test_client.save(db)

    driver = Driver(
        client_id=test_client.id,
        first_name="John",
        last_name="Bigint",
    )
    await driver.save(db)

    return test_client, driver


class TestTelegramLinkBigint:
    """
    Reproduces the INT32 overflow bug:
    POST /api/v1/public/apply/{token}/telegram/link with a Telegram chat ID
    larger than 2,147,483,647 must succeed (200) and round-trip through the DB.
    """

    @pytest.mark.asyncio
    async def test_link_telegram_bigint_chat_id_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Saving telegram_chat_id = 7173121472 must not crash with INT32 overflow."""
        _, driver = await _make_client_and_driver(db)
        token = driver.application_token

        response = await client.post(
            f"/api/v1/public/apply/{token}/telegram/link",
            json={"telegram_chat_id": BIGINT_CHAT_ID},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["driver_name"] == "John Bigint"

    @pytest.mark.asyncio
    async def test_link_telegram_bigint_chat_id_persisted_in_db(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """After a successful link, the DB row must store the exact bigint value."""
        _, driver = await _make_client_and_driver(db)
        token = driver.application_token

        response = await client.post(
            f"/api/v1/public/apply/{token}/telegram/link",
            json={"telegram_chat_id": BIGINT_CHAT_ID},
        )
        assert response.status_code == 200, response.text

        # Reload the DriverApplication and verify the stored value.
        result = await db.exec(
            select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = result.one_or_none()
        assert app is not None, "DriverApplication row not found"
        assert app.telegram_chat_id == BIGINT_CHAT_ID


class TestChatIdBuysNothing:
    """A Telegram chat id is not a credential and cannot be spent as one.

    ``GET /api/v1/public/telegram/session/{telegram_chat_id}`` took no
    authentication and returned ``driver.application_token`` — the credential
    that authorises every other route on this surface — to anyone naming a
    linked chat id.  A chat id is a small integer that appears in bot logs and
    webhook payloads and is known to everyone in the chat.
    """

    @pytest.mark.asyncio
    async def test_a_linked_chat_id_does_not_resolve_to_the_application_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The whole attack: link a chat, then ask for its token by chat id."""
        _, driver = await _make_client_and_driver(db)
        token = driver.application_token

        link_resp = await client.post(
            f"/api/v1/public/apply/{token}/telegram/link",
            json={"telegram_chat_id": BIGINT_CHAT_ID},
        )
        assert link_resp.status_code == 200, link_resp.text

        session_resp = await client.get(
            f"/api/v1/public/telegram/session/{BIGINT_CHAT_ID}"
        )

        assert session_resp.status_code == 404, session_resp.text
        assert token not in session_resp.text
