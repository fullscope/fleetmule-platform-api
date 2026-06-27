"""Integration tests for carrier-owner billing (balance / topup / ledger)."""

import pytest
from fleetmule_core.models.billing import LedgerEntryType
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.services.billing import balance_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio


async def _make_carrier(db: AsyncSession, usdot: str = "9990001") -> Client:
    carrier = Client(
        name="Billing Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


class TestBalanceAccess:
    async def test_non_owner_gets_403(self, client: AsyncClient, test_token: str):
        # test_user has no carrier_owner role.
        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_owner_gets_zero_balance(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, test_user, carrier)

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["balance_cents"] == 0
        assert body["min_topup_cents"] == 5000


class TestTopupValidation:
    async def test_topup_below_minimum_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990002")
        await give_carrier_access(db, test_user, carrier)

        res = await client.post(
            "/api/v1/users/me/billing/topup",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"amount_cents": 1000, "payment_method_id": "pm_test"},
        )
        assert res.status_code == 422


class TestLedgerAndBalance:
    async def test_debit_goes_negative_and_appears_in_ledger(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="9990003")
        await give_carrier_access(db, test_user, carrier)

        # Owner resolves to test_user; a PSP debit larger than the (zero)
        # balance must be allowed and leave a negative balance.
        owner = await balance_service.resolve_billing_owner(db, carrier.id)
        assert owner is not None and owner.id == test_user.id

        await balance_service.debit(
            db,
            owner.id,
            10000,
            entry_type=LedgerEntryType.psp,
            description="PSP screening",
            carrier_id=carrier.id,
        )

        res = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        assert res.json()["balance_cents"] == -10000

        ledger = await client.get(
            "/api/v1/users/me/billing/ledger",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert ledger.status_code == 200
        items = ledger.json()["items"]
        assert len(items) == 1
        assert items[0]["entry_type"] == "psp"
        assert items[0]["amount_cents"] == -10000
        assert items[0]["balance_after_cents"] == -10000


class TestBillingDetails:
    _VALID = {
        "name": "Asrorbek Arabjanov",
        "address_line1": "942 Rose Blossom Drive",
        "city": "Cupertino",
        "state": "California",
        "postal_code": "95014",
        "country": "United States",
        "email": "arabjnv@alumni.stanford.edu",
    }

    async def _owner(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)

    async def test_get_unsaved_returns_profile_prefill(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990010")
        res = await client.get(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["is_saved"] is False
        assert body["email"] == test_user.email
        assert body["country"] == "United States"

    async def test_put_then_get_roundtrips_saved_details(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990011")
        headers = {"Authorization": f"Bearer {test_token}"}

        put = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers=headers,
            json=self._VALID,
        )
        assert put.status_code == 200
        assert put.json()["is_saved"] is True

        got = await client.get(
            "/api/v1/users/me/billing/billing-details", headers=headers
        )
        assert got.status_code == 200
        body = got.json()
        assert body["is_saved"] is True
        assert body["name"] == self._VALID["name"]
        assert body["city"] == "Cupertino"

    async def test_put_missing_required_field_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990012")
        bad = {k: v for k, v in self._VALID.items() if k != "postal_code"}
        res = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
            json=bad,
        )
        assert res.status_code == 422

    async def test_put_blank_name_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        await self._owner(db, test_user, "9990013")
        res = await client.put(
            "/api/v1/users/me/billing/billing-details",
            headers={"Authorization": f"Bearer {test_token}"},
            json={**self._VALID, "name": "   "},
        )
        assert res.status_code == 422
