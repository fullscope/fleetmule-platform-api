"""Starpoint must round-trip through the carrier settings API.

Found live on 2026-09-17: ``provider_defaults`` in core accepted ``starpoint``
but the API's ``DefaultProvidersUpdate`` / ``DefaultProvidersSettings``
Literals did not — a PATCH answered 422 and a GET on a carrier already set to
``starpoint`` answered 500.
"""

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _carrier(db: AsyncSession, admin_user: User, usdot: str) -> Carrier:
    carrier = Carrier(
        name="Starpoint Co", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    return carrier


@pytest.mark.asyncio
async def test_starpoint_round_trips_through_settings(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _carrier(db, admin_user, usdot="SPSET001")
    headers = {"Authorization": f"Bearer {admin_token}"}

    resp = await client.patch(
        f"/api/v1/carriers/{carrier.id}/settings",
        json={"default_providers": {"mvr": "starpoint"}},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["default_providers"]["mvr"] == "starpoint"

    resp = await client.get(f"/api/v1/carriers/{carrier.id}/settings", headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.json()["default_providers"]["mvr"] == "starpoint"


@pytest.mark.asyncio
async def test_settings_read_survives_a_starpoint_value_already_stored(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _carrier(db, admin_user, usdot="SPSET002")
    carrier.settings = {
        "default_providers": {"mvr": "starpoint", "drug_test": "medstop"}
    }
    await carrier.save(db)

    resp = await client.get(
        f"/api/v1/carriers/{carrier.id}/settings",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["default_providers"] == {
        "mvr": "starpoint",
        "drug_test": "medstop",
    }
