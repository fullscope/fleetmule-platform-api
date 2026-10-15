"""What a driver list row carries.

Covers GET /api/v1/carriers/{client_id}/drivers/ — the Drivers page and,
through the agent tool surface, ``list_drivers``.
"""

import json

import pytest
from fleetmule_agents.rest.shaping import shape_response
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


async def _list(client: AsyncClient, token: str, carrier: Client) -> str:
    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/drivers/",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    return resp.text


def _by_id(body: str) -> dict[int, dict]:
    return {row["id"]: row for row in json.loads(body)["items"]}


async def _rows(client: AsyncClient, token: str, carrier: Client) -> dict[int, dict]:
    return _by_id(await _list(client, token, carrier))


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

    @pytest.mark.asyncio
    async def test_list_drivers_returns_middle_name_or_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, admin_user, usdot="8830002")
        with_middle = await _driver(
            db,
            carrier,
            first_name="JOSEPH",
            middle_name="RAYKWON BARTLEY",
            last_name="WILLETT",
        )
        without_middle = await _driver(db, carrier, first_name="EVA", last_name="COE")

        rows = await _rows(client, admin_token, carrier)

        assert rows[with_middle.id]["middle_name"] == "RAYKWON BARTLEY"
        assert rows[without_middle.id]["middle_name"] is None

    @pytest.mark.asyncio
    async def test_list_drivers_shaped_for_the_agent_keeps_middle_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """What the model reads: fleetmule-agents' projection of the response,
        which drops nulls — so an absent ``middle_name`` must mean "has none"."""
        carrier = await _carrier(db, admin_user, usdot="8830003")
        with_middle = await _driver(
            db,
            carrier,
            first_name="JOSEPH",
            middle_name="RAYKWON BARTLEY",
            last_name="WILLETT",
        )
        without_middle = await _driver(db, carrier, first_name="EVA", last_name="COE")

        body = await _list(client, admin_token, carrier)
        shaped = _by_id(shape_response("list_drivers", body))

        assert shaped[with_middle.id]["middle_name"] == "RAYKWON BARTLEY"
        assert "middle_name" not in shaped[without_middle.id]
