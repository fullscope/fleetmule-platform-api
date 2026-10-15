"""Integration tests — PUT /api/v1/admin/delinquency/steps (ENG-1134).

Saving the flow used to delete every step and insert new ones.  Accounts point
at their step by id, and a missing step reads as the first one, so any save —
a rename was enough — unblocked every restricted and suspended carrier until
its next evaluation and restarted everyone's escalation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.services.billing import delinquency_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio

URL = "/api/v1/admin/delinquency/steps"


async def _restricted_owner(db: AsyncSession, user, usdot: str):
    """*user* owns a carrier and has sat in Restricted for ten days."""
    carrier = Client(name="Flow Carrier", usdot_number=usdot)
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    steps = await delinquency_service.get_or_seed_flow(db)
    restricted = next(s for s in steps if s.name == "Restricted")
    account = UserBillingAccount(
        user_id=user.id,
        balance_cents=-5_000,
        delinquency_step_id=restricted.id,
        delinquency_since=datetime.now(UTC) - timedelta(days=10),
    )
    await account.save(db)
    return carrier, account, restricted


async def test_only_a_super_admin_may_save(client: AsyncClient, test_token: str):
    res = await client.put(
        URL, headers={"Authorization": f"Bearer {test_token}"}, json={"steps": []}
    )
    assert res.status_code == 403


async def test_a_rename_leaves_restricted_carriers_restricted(
    client: AsyncClient, db: AsyncSession, test_user, super_admin_token: str
):
    carrier, account, restricted = await _restricted_owner(db, test_user, "7770001")
    since = account.delinquency_since
    headers = {"Authorization": f"Bearer {super_admin_token}"}
    flow = (await client.get(URL, headers=headers)).json()
    ids = [s["id"] for s in flow]
    flow[3] = {**flow[3], "name": "Screenings paused"}

    res = await client.put(URL, headers=headers, json={"steps": flow})

    assert res.status_code == 200
    saved = res.json()
    assert [s["id"] for s in saved] == ids
    assert saved[3]["name"] == "Screenings paused"
    await db.refresh(account)
    assert account.delinquency_step_id == restricted.id
    assert account.delinquency_since == since
    status = await delinquency_service.evaluate_carrier_status(db, carrier.id)
    assert status == {
        "step": "Screenings paused",
        "blocks_charges": True,
        "blocks_platform": False,
    }


async def test_a_removed_step_moves_its_accounts_at_once(
    client: AsyncClient, db: AsyncSession, test_user, super_admin_token: str
):
    carrier, account, restricted = await _restricted_owner(db, test_user, "7770002")
    headers = {"Authorization": f"Bearer {super_admin_token}"}
    flow = (await client.get(URL, headers=headers)).json()

    res = await client.put(
        URL,
        headers=headers,
        json={"steps": [s for s in flow if s["id"] != restricted.id]},
    )

    assert res.status_code == 200
    assert [s["name"] for s in res.json()] == [
        "Active",
        "Grace",
        "Warning",
        "Suspended",
    ]
    # -$50 is a Grace balance. The account is placed there now, not left
    # reading as Active until the next sweep.
    status = await delinquency_service.evaluate_carrier_status(db, carrier.id)
    assert status["step"] == "Grace"


@pytest.mark.parametrize(
    ("index", "patch", "message"),
    [
        (0, {"blocks_platform": True}, "cannot block"),
        (2, {"name": "Grace"}, "Two steps are named"),
        (2, {"min_balance_cents": -5_000}, "Thresholds must go down"),
    ],
)
async def test_a_flow_that_would_misbehave_is_refused(
    client: AsyncClient, super_admin_token: str, index, patch, message
):
    headers = {"Authorization": f"Bearer {super_admin_token}"}
    flow = (await client.get(URL, headers=headers)).json()
    flow[index] = {**flow[index], **patch}

    res = await client.put(URL, headers=headers, json={"steps": flow})

    assert res.status_code == 422
    assert message in res.json()["detail"]
    # Nothing changed.
    again = (await client.get(URL, headers=headers)).json()
    assert [s["name"] for s in again] == [
        "Active",
        "Grace",
        "Warning",
        "Restricted",
        "Suspended",
    ]
