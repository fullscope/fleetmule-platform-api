"""
Integration tests for Telegram link endpoints using a large (> INT32) chat ID.

Regression test for:
  asyncpg.DataError: invalid input for query argument $2: 7173121472
  (value out of int32 range)

Endpoints covered:
  POST /api/v1/public/apply/{token}/telegram/link
  GET  /api/v1/public/telegram/session/{telegram_chat_id}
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
        result = await db.execute(
            select(DriverApplication).where(DriverApplication.driver_id == driver.id)
        )
        app = result.scalars().one_or_none()
        assert app is not None, "DriverApplication row not found"
        assert app.telegram_chat_id == BIGINT_CHAT_ID

    @pytest.mark.asyncio
    async def test_get_telegram_session_resolves_bigint_chat_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """GET /telegram/session/{chat_id} must resolve a previously linked bigint chat ID."""
        _, driver = await _make_client_and_driver(db)
        token = driver.application_token

        # Link first.
        link_resp = await client.post(
            f"/api/v1/public/apply/{token}/telegram/link",
            json={"telegram_chat_id": BIGINT_CHAT_ID},
        )
        assert link_resp.status_code == 200, link_resp.text

        # Now resolve the session via the bigint chat ID.
        session_resp = await client.get(
            f"/api/v1/public/telegram/session/{BIGINT_CHAT_ID}"
        )

        assert session_resp.status_code == 200, session_resp.text
        data = session_resp.json()
        assert data["driver_name"] == "John Bigint"
        assert data["token"] == token
