"""Request inputs that reach a query or a provider carry a bound (ENG-1045).

Each case sends one value past the bound, which must be refused with 422, and
one at the bound, which must not be.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _carrier_for(db, user) -> Client:
    carrier = Client(name="Bounds Co", usdot_number="7100451", driver_count=0)
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def test_vehicle_dvir_defects_limit(
    client: AsyncClient, db, test_user, test_token
):
    carrier = await _carrier_for(db, test_user)
    vehicle = Vehicle(
        client_id=carrier.id, unit_number="B-1", type="tractor", status="active"
    )
    await vehicle.save(db)
    url = f"/api/v1/carriers/{carrier.id}/vehicles/{vehicle.id}/dvir-defects"

    assert (
        await client.get(url, params={"limit": 101}, headers=_auth(test_token))
    ).status_code == 422
    assert (
        await client.get(url, params={"limit": 0}, headers=_auth(test_token))
    ).status_code == 422
    resp = await client.get(url, params={"limit": 100}, headers=_auth(test_token))
    assert resp.status_code == 200


async def test_quest_collection_site_filters(
    client: AsyncClient, db, test_user, test_token
):
    carrier = await _carrier_for(db, test_user)
    candidate = Driver(
        client_id=carrier.id,
        first_name="Test",
        last_name="Candidate",
        license_number="DL100451",
        license_state="CA",
        date_of_birth=date(1990, 3, 20),
        status=DriverStatus.screening,
    )
    await candidate.save(db)
    url = (
        f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
        "/drug-test/quest/collection-sites"
    )

    for name, limit in (("q", 200), ("postal_code", 20), ("state", 64)):
        over = await client.get(
            url, params={name: "9" * (limit + 1)}, headers=_auth(test_token)
        )
        assert over.status_code == 422, name
        at = await client.get(
            url, params={name: "9" * limit}, headers=_auth(test_token)
        )
        # Past validation and into the handler, which refuses because the
        # carrier's drug-test provider is not Quest.
        assert at.status_code == 400, name
        assert "requires 'quest'" in at.json()["detail"], name


async def test_admin_subscription_client_search(client: AsyncClient, super_admin_token):
    url = "/api/v1/admin/subscription/clients"
    over = await client.get(
        url, params={"q": "x" * 201}, headers=_auth(super_admin_token)
    )
    assert over.status_code == 422
    at = await client.get(
        url, params={"q": "x" * 200}, headers=_auth(super_admin_token)
    )
    assert at.status_code == 200


async def test_research_carrier_name(client: AsyncClient, test_token):
    service = MagicMock()
    service.get_carriers_by_name = AsyncMock(return_value=[])
    with patch("src.api.v1.endpoints.research.get_fmcsa_service", return_value=service):
        over = await client.get(
            f"/api/v1/research/carriers/name/{'a' * 121}", headers=_auth(test_token)
        )
        at = await client.get(
            f"/api/v1/research/carriers/name/{'a' * 120}", headers=_auth(test_token)
        )
    assert over.status_code == 422
    assert at.status_code == 200
    service.get_carriers_by_name.assert_awaited_once_with("a" * 120)
