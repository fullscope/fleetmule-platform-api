"""Integration tests for carrier-owner subscriptions + super-admin config."""

import pytest
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionStatus,
)
from fleetmule_core.services.billing import subscription_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import subscription as sub_ep
from src.services import subscription_webhook
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio


async def _make_carrier(db: AsyncSession, usdot: str = "8880001") -> Client:
    carrier = Client(
        name="Sub Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _seed_account(db: AsyncSession, user_id: int) -> None:
    """Pre-create a billing account with a customer id so checkout skips Stripe."""
    account = UserBillingAccount(user_id=user_id, stripe_customer_id="cus_test")
    await account.save(db)


class _FakeStripe:
    configured = True

    def ensure_price(self, *, tier_name, unit_amount_cents):
        return "price_fake"

    def ensure_coupon(self, *, amount_off_cents, name=None):
        return "coupon_fake"

    def create_checkout_session(self, **kwargs):
        return {"id": "cs_fake", "url": "https://checkout.stripe.test/cs_fake"}

    def create_billing_portal_session(self, **kwargs):
        return {"url": "https://portal.stripe.test/session"}


class TestSubscriptionTiers:
    async def test_non_owner_gets_403(self, client: AsyncClient, test_token: str):
        res = await client.get(
            "/api/v1/users/me/billing/subscription/tiers",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_owner_gets_seeded_tiers(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, test_user, carrier)
        res = await client.get(
            "/api/v1/users/me/billing/subscription/tiers",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        names = [t["name"] for t in res.json()]
        assert names == ["Tier 1", "Tier 2", "Tier 3", "Tier 4", "Enterprise"]


class TestSubscriptionState:
    async def test_defaults_to_tier1_for_zero_trucks(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="8880010")
        await give_carrier_access(db, test_user, carrier)
        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "incomplete"
        assert body["truck_count"] == 0
        assert body["matched_tier"]["name"] == "Tier 1"
        assert body["terms_url"].startswith("https://fleetmule.com/terms")


class TestCheckout:
    async def test_checkout_requires_terms(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880020")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())
        tiers = await subscription_service.get_or_seed_tiers(db)
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[0].id, "terms_accepted": False},
        )
        assert res.status_code == 400

    async def test_checkout_enterprise_blocked(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880021")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())
        tiers = await subscription_service.get_or_seed_tiers(db)
        enterprise = next(t for t in tiers if t.is_enterprise)
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": enterprise.id, "terms_accepted": True},
        )
        assert res.status_code == 409

    async def test_checkout_returns_url(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880022")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())
        tiers = await subscription_service.get_or_seed_tiers(db)
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[0].id, "terms_accepted": True},
        )
        assert res.status_code == 200
        assert res.json()["url"].startswith("https://checkout.stripe.test/")


class TestAdminTiers:
    async def test_non_super_admin_403(
        self, client: AsyncClient, test_token: str
    ):
        res = await client.get(
            "/api/v1/admin/subscription/tiers",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_super_admin_reads_and_updates(
        self, client: AsyncClient, super_admin_token: str
    ):
        res = await client.get(
            "/api/v1/admin/subscription/tiers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        assert len(res.json()) == 5

        res = await client.put(
            "/api/v1/admin/subscription/tiers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "tiers": [
                    {"name": "Small", "max_trucks": 10, "price_cents": 50000},
                    {
                        "name": "Big",
                        "max_trucks": None,
                        "price_cents": 0,
                        "is_enterprise": True,
                    },
                ]
            },
        )
        assert res.status_code == 200
        assert [t["name"] for t in res.json()] == ["Small", "Big"]


class TestAdminDiscount:
    async def test_non_super_admin_403(
        self, client: AsyncClient, test_token: str, test_user
    ):
        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/discount",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_set_and_read_discount(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8880030")
        await give_carrier_access(db, test_user, carrier)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/discount",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"discount_cents": 10000, "note": "loyal"},
        )
        assert res.status_code == 200
        assert res.json()["discount_cents"] == 10000

        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/discount",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        assert res.json()["discount_cents"] == 10000


class TestSubscriptionWebhook:
    async def test_invoice_paid_records_payment_idempotent(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8880040")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_test",
        )
        await sub.save(db)

        event = {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_test",
                    "subscription": "sub_test",
                    "amount_paid": 75000,
                    "payment_intent": "pi_test",
                    "status_transitions": {"paid_at": 1_700_000_000},
                    "lines": {
                        "data": [
                            {
                                "period": {
                                    "start": 1_700_000_000,
                                    "end": 1_702_600_000,
                                }
                            }
                        ]
                    },
                    "total_discount_amounts": [],
                }
            },
        }

        await subscription_webhook.process_stripe_event(db, event)
        await subscription_webhook.process_stripe_event(db, event)  # re-delivery

        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        assert len(payments) == 1
        assert payments[0].amount_cents == 75000
        assert payments[0].status == "paid"
