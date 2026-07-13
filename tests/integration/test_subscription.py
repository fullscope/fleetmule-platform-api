"""Integration tests for carrier-owner subscriptions + super-admin config."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle, VehicleStatus, VehicleType
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionStatus,
)
from fleetmule_core.services.billing import subscription_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import subscription as sub_ep
from src.services import stripe_webhook_registration as swr
from src.services import subscription_billing as sb_billing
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

    def __init__(self):
        self.ensure_price_calls: list[dict] = []
        self.ensure_coupon_calls: list[dict] = []
        self.checkout_calls: list[dict] = []

    def ensure_price(self, *, tier_name, unit_amount_cents, interval="month"):
        self.ensure_price_calls.append(
            {
                "tier_name": tier_name,
                "unit_amount_cents": unit_amount_cents,
                "interval": interval,
            }
        )
        return f"price_fake_{interval}"

    def ensure_coupon(self, *, amount_off_cents, name=None):
        self.ensure_coupon_calls.append({"amount_off_cents": amount_off_cents})
        return "coupon_fake"

    def create_checkout_session(self, **kwargs):
        self.checkout_calls.append(kwargs)
        return {"id": "cs_fake", "url": "https://checkout.stripe.test/cs_fake"}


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
        assert body["matched_tier"]["annual_price_cents"] == 750_000
        assert body["billing_interval"] == "month"
        assert body["terms_url"].startswith("https://fleetmule.com/terms")

    async def test_annual_subscription_prices_at_annual_rate(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="8880011")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]  # $750/mo, $7,500/yr
        await subscription_service.set_discount(db, test_user.id, discount_cents=5_000)

        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            billing_interval="year",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_year",
        )
        await sub.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["billing_interval"] == "year"
        assert body["base_price_cents"] == 750_000
        # $50/mo discount → $600 off the annual price.
        assert body["effective_price_cents"] == 690_000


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

    async def test_checkout_annual_uses_annual_price(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880023")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]  # $750/mo, $7,500/yr

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "year",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200

        # The annual price (not the monthly one) was created at interval=year.
        assert fake.ensure_price_calls == [
            {
                "tier_name": tier1.name,
                "unit_amount_cents": tier1.annual_price_cents,
                "interval": "year",
            }
        ]
        # The created price id was memoized on the annual column, and the chosen
        # interval was stamped on both the session metadata and the sub row.
        refreshed_tier = await subscription_service.get_or_seed_tiers(db)
        assert refreshed_tier[0].annual_stripe_price_id == "price_fake_year"
        assert refreshed_tier[0].stripe_price_id is None
        assert fake.checkout_calls[0]["metadata"]["billing_interval"] == "year"
        sub = await subscription_service.get_subscription(db, test_user.id)
        assert str(sub.billing_interval) == "year"

    async def test_checkout_annual_applies_12x_discount_coupon(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880024")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await subscription_service.set_discount(db, test_user.id, discount_cents=5_000)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tiers[0].id,
                "billing_interval": "year",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200
        # $50/mo discount → $600 off the annual invoice.
        assert fake.ensure_coupon_calls == [{"amount_off_cents": 60_000}]

    async def test_checkout_annual_blocked_when_no_annual_price(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880025")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]
        tier1.annual_price_cents = 0  # no annual price configured
        await tier1.save(db)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "year",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 409


class TestAdminTiers:
    async def test_non_super_admin_403(self, client: AsyncClient, test_token: str):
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


class _FakeWebhookStripe:
    def __init__(self, *, configured=True, result=None, secret_configured=False):
        self.configured = configured
        self._result = result or {
            "id": "we_1",
            "url": "",
            "secret": None,
            "created": False,
            "updated": False,
        }
        self._secret_configured = secret_configured
        self.secret_set: str | None = None
        self.ensure_called_with: dict | None = None

    def ensure_webhook_endpoint(self, *, url, enabled_events):
        self.ensure_called_with = {"url": url, "events": enabled_events}
        return self._result

    def set_webhook_secret(self, secret):
        self.secret_set = secret

    @property
    def webhook_secret_configured(self):
        return self._secret_configured or self.secret_set is not None


class TestWebhookAutoRegister:
    async def test_skips_when_no_public_url(self, monkeypatch):
        fake = _FakeWebhookStripe()
        monkeypatch.setattr(swr, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(
            swr, "get_settings", lambda: SimpleNamespace(API_BASE_URL="")
        )
        await swr.ensure_stripe_webhook_registered()
        assert fake.ensure_called_with is None

    async def test_skips_localhost(self, monkeypatch):
        fake = _FakeWebhookStripe()
        monkeypatch.setattr(swr, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(
            swr,
            "get_settings",
            lambda: SimpleNamespace(API_BASE_URL="http://localhost:8000"),
        )
        await swr.ensure_stripe_webhook_registered()
        assert fake.ensure_called_with is None

    async def test_creates_and_captures_secret(self, monkeypatch):
        fake = _FakeWebhookStripe(
            result={
                "id": "we_1",
                "url": "",
                "secret": "whsec_x",
                "created": True,
                "updated": False,
            }
        )
        monkeypatch.setattr(swr, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(
            swr,
            "get_settings",
            lambda: SimpleNamespace(API_BASE_URL="https://api.example.com"),
        )
        await swr.ensure_stripe_webhook_registered()
        assert (
            fake.ensure_called_with["url"]
            == "https://api.example.com/api/v1/webhooks/stripe"
        )
        assert set(fake.ensure_called_with["events"]) == set(swr.WEBHOOK_EVENTS)
        assert fake.secret_set == "whsec_x"

    async def test_idempotent_when_exists(self, monkeypatch):
        fake = _FakeWebhookStripe(secret_configured=True)  # created=False
        monkeypatch.setattr(swr, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(
            swr,
            "get_settings",
            lambda: SimpleNamespace(API_BASE_URL="https://api.example.com"),
        )
        await swr.ensure_stripe_webhook_registered()
        assert fake.ensure_called_with is not None  # it checked/ensured
        assert fake.secret_set is None  # did not create → nothing to capture


async def _tractors(db: AsyncSession, carrier_id: int, n: int) -> None:
    for i in range(n):
        v = Vehicle(
            client_id=carrier_id,
            unit_number=f"U{carrier_id}-{i}",
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await v.save(db)


class _FakeSyncStripe:
    def __init__(self):
        self.modify_calls: list[dict] = []

    def ensure_price(self, *, tier_name, unit_amount_cents, interval="month"):
        suffix = "_year" if interval == "year" else ""
        return f"price_{tier_name.replace(' ', '_')}{suffix}"

    def modify_subscription_price(
        self, *, subscription_id, price_id, proration_behavior
    ):
        self.modify_calls.append(
            {
                "sub": subscription_id,
                "price": price_id,
                "proration": proration_behavior,
            }
        )


class TestExactNextCycleUpgrade:
    async def test_scheduling_syncs_stripe_price_next_cycle(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880050")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1, tier3 = tiers[0], tiers[2]
        await _tractors(db, carrier.id, 60)  # → Tier 3

        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_x",
            current_period_end=datetime.now(UTC) + timedelta(days=20),
        )
        await sub.save(db)

        fake = _FakeSyncStripe()
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)
        await sb_billing.evaluate_and_sync(db, sub, tiers=tiers)

        # Upgrade scheduled AND pushed to Stripe with proration none (next cycle).
        assert sub.scheduled_tier_id == tier3.id
        assert len(fake.modify_calls) == 1
        assert fake.modify_calls[0]["sub"] == "sub_x"
        assert fake.modify_calls[0]["proration"] == "none"
        # Current tier is unchanged this cycle (still billed Tier 1).
        assert sub.tier_id == tier1.id

    async def test_dropback_reverts_stripe_price(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880051")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier2, tier4 = tiers[1], tiers[3]
        await _tractors(db, carrier.id, 10)  # within Tier 2

        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier2.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_y",
            scheduled_tier_id=tier4.id,  # stale pending upgrade
        )
        await sub.save(db)

        fake = _FakeSyncStripe()
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)
        await sb_billing.evaluate_and_sync(db, sub, tiers=tiers)

        # Pending upgrade cleared AND Stripe reverted to the current tier price.
        assert sub.scheduled_tier_id is None
        assert len(fake.modify_calls) == 1
        assert fake.modify_calls[0]["price"] == "price_Tier_2"

    async def test_no_stripe_call_when_nothing_changes(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880053")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await _tractors(db, carrier.id, 10)  # within Tier 1? 10 → Tier 1
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_n",
        )
        await sub.save(db)
        fake = _FakeSyncStripe()
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)
        await sb_billing.evaluate_and_sync(db, sub, tiers=tiers)
        assert sub.scheduled_tier_id is None
        assert fake.modify_calls == []  # no transition → no Stripe call

    async def test_invoice_reconciles_tier_to_billed_price(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8880052")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1, tier3 = tiers[0], tiers[2]
        tier3.stripe_price_id = "price_t3"
        await tier3.save(db)

        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_z",
            scheduled_tier_id=tier3.id,
        )
        await sub.save(db)

        event = {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_z",
                    "subscription": "sub_z",
                    "amount_paid": 150000,
                    "status_transitions": {"paid_at": 1_700_000_000},
                    "lines": {
                        "data": [
                            {
                                "period": {
                                    "start": 1_700_000_000,
                                    "end": 1_702_600_000,
                                },
                                "price": {"id": "price_t3"},
                            }
                        ]
                    },
                    "total_discount_amounts": [],
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.tier_id == tier3.id  # caught up to the billed tier
        assert refreshed.scheduled_tier_id is None  # consumed upgrade cleared

    async def test_invoice_reconciles_annual_price_and_sets_interval(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8880054")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]
        tier1.annual_stripe_price_id = "price_t1_year"
        await tier1.save(db)

        # A monthly sub whose renewal invoice is billed at the annual price id —
        # the reconcile must match the annual column and flip the interval.
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_annual",
        )
        await sub.save(db)

        event = {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_annual",
                    "subscription": "sub_annual",
                    "amount_paid": 750000,
                    "status_transitions": {"paid_at": 1_700_000_000},
                    "lines": {
                        "data": [
                            {
                                "period": {
                                    "start": 1_700_000_000,
                                    "end": 1_731_536_000,
                                },
                                "price": {"id": "price_t1_year"},
                            }
                        ]
                    },
                    "total_discount_amounts": [],
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.tier_id == tier1.id
        assert str(refreshed.billing_interval) == "year"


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

    async def test_handles_real_stripe_object_event(self, db: AsyncSession, test_user):
        # Regression: Stripe SDK objects don't support .get(); the webhook must
        # normalize a StripeObject event to a plain dict before dispatching.
        from stripe import StripeObject

        carrier = await _make_carrier(db, usdot="8880060")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_obj",
        )
        await sub.save(db)

        event = StripeObject.construct_from(
            {
                "type": "invoice.payment_succeeded",
                "data": {
                    "object": {
                        "id": "in_obj",
                        "subscription": "sub_obj",
                        "amount_paid": 75000,
                        "status_transitions": {"paid_at": 1_700_000_000},
                        "lines": {"data": [{"period": {"start": 1, "end": 2}}]},
                        "total_discount_amounts": [],
                    }
                },
            },
            "sk_test",
        )
        # Must not raise (previously AttributeError: 'get' on StripeObject).
        await subscription_webhook.process_stripe_event(db, event)

        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        assert len(payments) == 1
        assert payments[0].stripe_invoice_id == "in_obj"
