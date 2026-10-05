"""What a driver list row carries.

Covers GET /api/v1/carriers/{client_id}/drivers/ — the Drivers page and,
through the agent tool surface, ``list_drivers``.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import give_carrier_access


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Driver Rows Co", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


async def _driver(db: AsyncSession, carrier: Client, **fields) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        status="active",
        driver_type="company",
        **fields,
    )
    await driver.save(db)
    return driver


async def _rows(client: AsyncClient, token: str, carrier: Client) -> dict[int, dict]:
    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/drivers/",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    return {row["id"]: row for row in resp.json()["items"]}


class TestListDriversRow:
    @pytest.mark.asyncio
    async def test_list_drivers_with_phone_returns_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, admin_user, usdot="8830001")
        driver = await _driver(
            db, carrier, first_name="EVA", last_name="COE", phone="8326473000"
        )

        row = (await _rows(client, admin_token, carrier))[driver.id]

        assert row["phone"] == "8326473000"
