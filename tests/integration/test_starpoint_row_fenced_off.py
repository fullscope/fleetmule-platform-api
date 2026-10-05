"""A StarPoint account is the carrier's ``carrier_integrations`` row.

It used to have a table of its own; ``fleetmule-core`` moved it beside every
other integration's config (migration ``spci1a2b3c4d``), reached only through
``screening_account_service``. That puts the row in reach of two routers
written for other providers, and neither may serve it:

* the telematics routes (``/integrations``), which would hand it out by id,
  let a PATCH or DELETE change it, and — through ``validate`` or ``sync`` —
  decrypt the carrier's StarPoint password and send it to a telematics vendor
  as an API token;
* the generic screening routes (``/integrations/screening``), where a PUT
  would replace the password without resetting the account's
  unverified/verified/invalid status.

Its only door is ``/screening-accounts``. Nothing in this repo enforces that
— ``is_screening_provider`` and ``SCREENING_SPECS`` in core do — so this is
the test that fails if either stops covering StarPoint.

Skipped while the pinned ``fleetmule-core`` predates that move: before it,
the account is not a ``carrier_integrations`` row and there is nothing to
fence. Delete the marker with the pin bump past that release.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.conftest import give_carrier_access

# Decided here rather than in conftest: the check needs the model imported,
# and conftest's import order is load-bearing (see PORTAL_LOGIN_IN_CORE there).
pytestmark = pytest.mark.skipif(
    "starpoint" not in IntegrationProvider.__members__,
    reason="fleetmule-core pin predates StarPoint accounts on carrier_integrations",
)


@pytest.mark.asyncio
async def test_generic_integration_routes_do_not_serve_the_starpoint_row(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = Client(
        name="StarPoint Fence Carrier",
        usdot_number="9500901",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, admin_user, carrier)
    auth = {"Authorization": f"Bearer {admin_token}"}
    base = f"/api/v1/carriers/{carrier.id}"

    saved = await client.put(
        f"{base}/screening-accounts/starpoint",
        json={"account_number": "12345", "username": "u", "password": "S3cretPass!"},
        headers=auth,
    )
    assert saved.status_code == 200

    # The account is the carrier's one carrier_integrations row.
    rows = (
        (
            await db.execute(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id
                )
            )
        )
        .scalars()
        .all()
    )
    assert [r.provider for r in rows] == [IntegrationProvider.starpoint]
    row_id = rows[0].id
    ciphertext = rows[0].api_token_encrypted
    settings_before = dict(rows[0].settings)
    assert saved.json()["id"] == row_id

    # Telematics list: not there.
    listed = await client.get(f"{base}/integrations/", headers=auth)
    assert listed.status_code == 200
    body = listed.json()
    items = body["items"] if isinstance(body, dict) else body
    assert items == []

    # Every telematics route that takes the row's id answers as though it did
    # not exist. validate and sync matter most: they decrypt the row's secret
    # and send it to the telematics vendor as an API token.
    by_id = f"{base}/integrations/{row_id}"
    refused = [
        await client.get(by_id, headers=auth),
        await client.patch(by_id, json={"status": "inactive"}, headers=auth),
        await client.delete(by_id, headers=auth),
        await client.post(f"{by_id}/validate", headers=auth),
        await client.post(f"{by_id}/sync", headers=auth),
        await client.post(f"{by_id}/webhook", headers=auth),
        await client.delete(f"{by_id}/webhook", headers=auth),
        await client.get(f"{by_id}/driver-mappings/", headers=auth),
    ]
    assert [r.status_code for r in refused] == [404] * len(refused)

    # Telematics create: refused, so no second row can be made beside it.
    created = await client.post(
        f"{base}/integrations/",
        json={"provider": "starpoint", "api_token": "x"},
        headers=auth,
    )
    assert created.status_code == 400, created.text

    # Generic screening routes: not listed, and unknown by name.
    screening = await client.get(f"{base}/integrations/screening/", headers=auth)
    assert screening.status_code == 200
    assert "starpoint" not in {i["provider"] for i in screening.json()}
    by_name = f"{base}/integrations/screening/starpoint"
    unknown = [
        await client.get(by_name, headers=auth),
        await client.put(
            by_name, json={"values": {"password": "overwritten"}}, headers=auth
        ),
        await client.delete(by_name, headers=auth),
        await client.post(f"{by_name}/validate", headers=auth),
    ]
    assert [r.status_code for r in unknown] == [404] * len(unknown)

    # After all of that the account is untouched and still served by its door.
    account = await client.get(f"{base}/screening-accounts/starpoint", headers=auth)
    assert account.status_code == 200
    assert account.json()["account_number"] == "12345"
    assert account.json()["has_password"] is True

    await db.refresh(rows[0])
    assert rows[0].api_token_encrypted == ciphertext
    assert rows[0].settings == settings_before

    # And the hub reports it.
    hub = await client.get(f"{base}/integrations/hub-status", headers=auth)
    assert hub.status_code == 200
