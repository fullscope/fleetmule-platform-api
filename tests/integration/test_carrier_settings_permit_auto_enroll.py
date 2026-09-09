"""Integration tests for the permit auto-enrollment block of carrier settings.

The PATCH is the only way to switch auto-enrollment on, and switching it on is
what lets a nightly sweep spend the carrier's money on the portals that charge
per vehicle. So the properties under test are: it reads back off for a carrier
that has never opted in, it takes a whole-block replace, an unknown role is
refused rather than silently dropped, and writing it never disturbs a sibling
settings block.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

SETTINGS = "/api/v1/carriers/{carrier_id}/settings"


async def _make_carrier(db: AsyncSession, *, usdot: str, **kwargs) -> Client:
    carrier = Client(name="Auto Enroll Co", usdot_number=usdot, **kwargs)
    await carrier.save(db)
    return carrier


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _patch(client: AsyncClient, token: str, carrier_id: int, body: dict | None):
    return await client.patch(
        SETTINGS.format(carrier_id=carrier_id),
        json={"permit_auto_enroll": body},
        headers={"Authorization": f"Bearer {token}"},
    )


async def _get(client: AsyncClient, token: str, carrier_id: int):
    return await client.get(
        SETTINGS.format(carrier_id=carrier_id),
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.mark.asyncio
async def test_defaults_to_disabled_with_a_complete_shape(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """Off for a carrier that has never opened the form, and renderable."""
    carrier = await _make_carrier(db, usdot="PAE00001")
    await _add_membership(db, admin_user, carrier)

    response = await _get(client, admin_token, carrier.id)

    assert response.status_code == 200
    block = response.json()["permit_auto_enroll"]
    assert block["enabled"] is False
    assert block["notify_roles"] == [
        "carrier_owner",
        "carrier_admin",
        "fleet_manager",
    ]
    assert block["min_missing"] == 1


@pytest.mark.asyncio
async def test_enabling_persists_the_whole_block(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="PAE00002")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {"enabled": True, "notify_roles": ["carrier_owner"], "min_missing": 3},
    )
    assert response.status_code == 200

    block = (await _get(client, admin_token, carrier.id)).json()["permit_auto_enroll"]
    assert block["enabled"] is True
    assert block["notify_roles"] == ["carrier_owner"]
    assert block["min_missing"] == 3


@pytest.mark.asyncio
async def test_unknown_notify_role_is_rejected(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="PAE00003")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client, admin_token, carrier.id, {"enabled": True, "notify_roles": ["driver"]}
    )

    assert response.status_code == 422
    # And nothing was stored, so the feature is still off.
    block = (await _get(client, admin_token, carrier.id)).json()["permit_auto_enroll"]
    assert block["enabled"] is False


@pytest.mark.asyncio
async def test_null_clears_the_block_back_to_disabled(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="PAE00004")
    await _add_membership(db, admin_user, carrier)

    await _patch(client, admin_token, carrier.id, {"enabled": True})
    assert (await _get(client, admin_token, carrier.id)).json()["permit_auto_enroll"][
        "enabled"
    ] is True

    assert (await _patch(client, admin_token, carrier.id, None)).status_code == 200
    assert (await _get(client, admin_token, carrier.id)).json()["permit_auto_enroll"][
        "enabled"
    ] is False


@pytest.mark.asyncio
async def test_writing_auto_enroll_leaves_a_sibling_block_alone(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """The settings blob is one JSON column — a partial write must not clobber."""
    carrier = await _make_carrier(db, usdot="PAE00005")
    await _add_membership(db, admin_user, carrier)

    chains = await client.patch(
        SETTINGS.format(carrier_id=carrier.id),
        json={"winter_chains": {"enabled": True}},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert chains.status_code == 200

    assert (
        await _patch(client, admin_token, carrier.id, {"enabled": True})
    ).status_code == 200

    body = (await _get(client, admin_token, carrier.id)).json()
    assert body["permit_auto_enroll"]["enabled"] is True
    assert body["winter_chains"]["enabled"] is True
