"""Integration tests for the winter-chains block of carrier settings.

The settings PATCH is the only way to switch the feature on, so this covers the
default-off read, the whole-block replace, validation of the per-state windows,
and that writing chains never disturbs a sibling settings block.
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
    carrier = Client(name="Chains Settings Co", usdot_number=usdot, **kwargs)
    await carrier.save(db)
    return carrier


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _patch(client: AsyncClient, token: str, carrier_id: int, body: dict):
    return await client.patch(
        SETTINGS.format(carrier_id=carrier_id),
        json={"winter_chains": body},
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.mark.asyncio
async def test_defaults_to_disabled_with_a_complete_shape(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """The form must be renderable without null checks even before opt-in."""
    carrier = await _make_carrier(db, usdot="WC000001")
    await _add_membership(db, admin_user, carrier)

    response = await client.get(
        SETTINGS.format(carrier_id=carrier.id),
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 200
    chains = response.json()["winter_chains"]
    assert chains["enabled"] is False
    assert chains["applies_to"] == ["tractor"]
    assert chains["states"] == []
    assert chains["notify_staff"]["enabled"] is False
    assert chains["notify_drivers"]["enabled"] is False


@pytest.mark.asyncio
async def test_enabling_persists_the_whole_block(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="WC000002")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {
            "enabled": True,
            "applies_to": ["tractor", "trailer"],
            "pre_season_lead_days": 30,
            "states": [
                {
                    "state": "co",
                    "start_month": 9,
                    "start_day": 1,
                    "end_month": 5,
                    "end_day": 31,
                }
            ],
            "notify_staff": {
                "enabled": True,
                "roles": ["fleet_manager"],
                "frequency": "weekly",
                "day_of_week": 0,
                "min_untagged": 2,
            },
            "notify_drivers": {
                "enabled": True,
                "channels": ["sms"],
                "interval_days": 5,
                "max_reminders": 2,
                "custom_message": "Unit {unit_number} needs chains",
            },
        },
    )

    assert response.status_code == 200
    chains = response.json()["winter_chains"]
    assert chains["enabled"] is True
    assert chains["states"][0]["state"] == "CO"  # normalised
    assert chains["notify_staff"]["roles"] == ["fleet_manager"]
    assert chains["notify_drivers"]["interval_days"] == 5

    await db.refresh(carrier)
    assert carrier.settings["winter_chains"]["enabled"] is True


@pytest.mark.asyncio
async def test_derived_law_fields_are_not_written_to_settings(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """``enforcement``/``penalty`` are read off CHAIN_LAWS, never stored.

    They are pydantic computed fields, so a plain ``model_dump()`` carries them
    into the request body and on into ``carrier.settings`` — a copy of the law
    table that goes stale the day a penalty changes, in exactly the blob core's
    schema says must not hold one.  The response still shows them; the row must
    not.
    """
    carrier = await _make_carrier(db, usdot="WC000009")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {
            "enabled": True,
            "states": [
                {"state": "CO", "start_month": 9, "end_month": 5, "end_day": 31},
                # A client echoing a previous GET back at us must not get its
                # stale copy persisted either.
                {
                    "state": "WA",
                    "start_month": 11,
                    "end_month": 4,
                    "end_day": 1,
                    "enforcement": "recommended",
                    "penalty": "$0",
                },
            ],
        },
    )

    assert response.status_code == 200
    # Derived on read, so the response carries the law's values, not the ones
    # the client sent.
    states = response.json()["winter_chains"]["states"]
    assert [(s["state"], s["enforcement"]) for s in states] == [
        ("CO", "required"),
        ("WA", "required"),
    ]
    assert states[0]["penalty"] == "$500 fine"

    await db.refresh(carrier)
    stored = carrier.settings["winter_chains"]["states"]
    assert [s["state"] for s in stored] == ["CO", "WA"]
    for season in stored:
        assert "enforcement" not in season
        assert "penalty" not in season


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["ZZ", "PA", "TX"])
async def test_unsupported_state_is_rejected(
    client: AsyncClient,
    db: AsyncSession,
    admin_user: User,
    admin_token: str,
    code: str,
):
    """Windows are only configurable for the nine chain-law states."""
    carrier = await _make_carrier(db, usdot=f"WC0003{ord(code[0]):02d}")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {
            "enabled": True,
            "states": [{"state": code, "start_month": 11, "end_month": 3}],
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_read_exposes_enforcement_for_the_settings_form(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """The form badges required vs recommended off the API, not a guess."""
    carrier = await _make_carrier(db, usdot="WC000008")
    await _add_membership(db, admin_user, carrier)
    await _patch(
        client,
        admin_token,
        carrier.id,
        {
            "enabled": True,
            "states": [
                {"state": "CO", "start_month": 9, "end_month": 5, "end_day": 31},
                {"state": "UT", "start_month": 10, "end_month": 4, "end_day": 1},
            ],
        },
    )

    response = await client.get(
        SETTINGS.format(carrier_id=carrier.id),
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 200
    states = response.json()["winter_chains"]["states"]
    assert [(s["state"], s["enforcement"], s["penalty"]) for s in states] == [
        ("CO", "required", "$500 fine"),
        ("UT", "recommended", None),
    ]


@pytest.mark.asyncio
async def test_impossible_day_is_rejected(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="WC000004")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {
            "enabled": True,
            "states": [
                {"state": "CO", "start_month": 2, "start_day": 30, "end_month": 5}
            ],
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_enabled_driver_notify_requires_a_channel(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(db, usdot="WC000005")
    await _add_membership(db, admin_user, carrier)

    response = await _patch(
        client,
        admin_token,
        carrier.id,
        {"enabled": True, "notify_drivers": {"enabled": True, "channels": []}},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_sibling_settings_blocks_survive_the_write(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(
        db, usdot="WC000006", settings={"hiring_requirements": {"mvr": "clean record"}}
    )
    await _add_membership(db, admin_user, carrier)

    response = await _patch(client, admin_token, carrier.id, {"enabled": True})

    assert response.status_code == 200
    await db.refresh(carrier)
    assert carrier.settings["hiring_requirements"] == {"mvr": "clean record"}
    assert carrier.settings["winter_chains"]["enabled"] is True


@pytest.mark.asyncio
async def test_null_clears_the_block(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    carrier = await _make_carrier(
        db, usdot="WC000007", settings={"winter_chains": {"enabled": True}}
    )
    await _add_membership(db, admin_user, carrier)

    response = await client.patch(
        SETTINGS.format(carrier_id=carrier.id),
        json={"winter_chains": None},
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 200
    assert response.json()["winter_chains"]["enabled"] is False
    await db.refresh(carrier)
    assert "winter_chains" not in (carrier.settings or {})
