"""Integration tests for carrier-owner subscriptions + super-admin config."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fleetmule_core.integrations.stripe import SubscriptionNotOnCustomer
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import Vehicle, VehicleStatus, VehicleType
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.onboarding import (
    CarrierOnboardingState,
    OnboardingStep,
)
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionStatus,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services.billing import subscription_service
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import admin_subscriptions as admin_sub_ep
from src.api.v1.endpoints import subscription as sub_ep
from src.core.security import get_password_hash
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


async def _make_user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Owner",
        last_name="User",
        hashed_password=get_password_hash("owner_password_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier_id: int, role_name: str
) -> None:
    """Directly assign a built-in carrier role (``carrier_id IS NULL`` row)."""
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name,
                CarrierRole.carrier_id.is_(None),
            )
        )
    ).first()
    assert role is not None, f"built-in role {role_name!r} not seeded"
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier_id, carrier_role_id=role.id
    ).save(db)


class _FakeStripe:
    configured = True

    def __init__(self):
        self.ensure_price_calls: list[dict] = []
        self.ensure_coupon_calls: list[dict] = []
        self.checkout_calls: list[dict] = []
        self.modify_calls: list[dict] = []
        # What Stripe holds for the customer, as checkout sees it (newest first).
        self.stripe_subscriptions: list[dict] = []
        self.list_error: Exception | None = None
        self.cancel_calls: list[tuple[str, bool]] = []
        self.expired_for: list[str] = []
        # Subscription ids that live on some other Stripe customer.
        self.on_another_customer: set[str] = set()

    def list_customer_subscriptions(self, customer_id):
        if self.list_error is not None:
            raise self.list_error
        return list(self.stripe_subscriptions)

    def expire_open_checkout_sessions(self, customer_id, *, mode="subscription"):
        self.expired_for.append(customer_id)
        return []

    def cancel_subscription(self, subscription_id, *, at_period_end=True):
        self.cancel_calls.append((subscription_id, at_period_end))
        return {"id": subscription_id}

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

    def modify_subscription_price(self, **kwargs):
        if kwargs.get("subscription_id") in self.on_another_customer:
            raise SubscriptionNotOnCustomer(kwargs["subscription_id"])
        self.modify_calls.append(kwargs)
        return {"id": kwargs.get("subscription_id")}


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

    async def test_exposes_custom_price_before_subscribe(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="8880012")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, annual_cents=900_000
        )
        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["custom_price_cents"] == 90_000
        assert body["custom_annual_price_cents"] == 900_000
        # Offered, but not yet the active plan.
        assert body["is_custom_price"] is False

    async def test_custom_subscription_prices_at_custom_rate(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="8880013")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, annual_cents=900_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="year",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_custom",
        )
        await sub.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["is_custom_price"] is True
        assert body["tier"] is None
        # Priced at the annual custom amount (no tier, no discount math).
        assert body["base_price_cents"] == 900_000
        assert body["effective_price_cents"] == 900_000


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

    async def test_checkout_custom_price_uses_client_price(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880026")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, annual_cents=900_000
        )
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"custom": True, "terms_accepted": True},
        )
        assert res.status_code == 200
        # Priced at the client's custom monthly amount, no discount coupon.
        assert fake.ensure_price_calls == [
            {
                "tier_name": "Custom plan",
                "unit_amount_cents": 90_000,
                "interval": "month",
            }
        ]
        assert fake.ensure_coupon_calls == []
        # Metadata flags a custom checkout and carries no tier id.
        meta = fake.checkout_calls[0]["metadata"]
        assert meta["custom"] == "1"
        assert "tier_id" not in meta
        # The per-client Stripe Price id is memoized on the client_discounts row
        # (not on a shared tier).
        row = await subscription_service.get_custom_price(db, test_user.id)
        assert row.custom_stripe_price_id == "price_fake_month"

    async def test_checkout_custom_price_annual(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880027")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, annual_cents=900_000
        )
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"custom": True, "billing_interval": "year", "terms_accepted": True},
        )
        assert res.status_code == 200
        assert fake.ensure_price_calls[0]["unit_amount_cents"] == 900_000
        assert fake.ensure_price_calls[0]["interval"] == "year"

    async def test_checkout_custom_blocked_when_no_price_set(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880028")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"custom": True, "terms_accepted": True},
        )
        assert res.status_code == 409


class TestCheckoutFromOnboarding:
    """ENG-1128: the carrier whose onboarding started the checkout must be one
    the billing account pays for. The webhook completes that carrier's plan
    step from the id, so an unchecked one let any carrier's step be marked."""

    async def test_a_carrier_on_the_account_is_stamped_on_the_session(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880098")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tiers[0].id,
                "terms_accepted": True,
                "carrier_id": carrier.id,
            },
        )

        assert res.status_code == 200
        call = fake.checkout_calls[0]
        assert call["metadata"]["carrier_id"] == str(carrier.id)
        assert f"/onboarding/{carrier.id}?checkout=success" in call["success_url"]

    async def test_someone_elses_carrier_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        mine = await _make_carrier(db, usdot="8880099")
        await give_carrier_access(db, test_user, mine)
        await _seed_account(db, test_user.id)
        other_owner = await _make_user(db, "other-owner-onboarding@example.com")
        theirs = await _make_carrier(db, usdot="8880100")
        await give_carrier_access(db, other_owner, theirs)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tiers[0].id,
                "terms_accepted": True,
                "carrier_id": theirs.id,
            },
        )

        assert res.status_code == 403
        assert fake.checkout_calls == []


class TestInheritedSubscription:
    """ENG-1139: a plan inherited through an ownership transfer is still a
    Stripe subscription on the previous owner's customer and card."""

    async def _inherited(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)
        await _seed_account(db, user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_previous_owner",
            cancel_at_period_end=True,
            started_at=datetime.now(UTC) - timedelta(days=40),
        )
        await sub.save(db)
        return tiers, sub

    async def test_a_plan_change_does_not_touch_the_previous_owners_subscription(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        tiers, sub = await self._inherited(db, test_user, "8880120")
        fake = _FakeStripe()
        fake.on_another_customer = {"sub_previous_owner"}
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[1].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        # Not changed in place: the new owner is sent to Checkout, which opens
        # on their own customer.
        assert fake.modify_calls == []
        assert res.json()["url"].startswith("https://checkout.stripe.test/")
        call = fake.checkout_calls[0]
        assert call["customer_id"] == "cus_test"
        # The period the previous owner paid for is not billed again as
        # "use before subscribing".
        assert not call.get("one_time_amount_cents")
        # The inherited plan stays as it is until that Checkout is paid.
        await db.refresh(sub)
        assert sub.stripe_subscription_id == "sub_previous_owner"
        assert sub.tier_id == tiers[0].id

    async def test_the_change_is_asked_to_check_whose_subscription_it_is(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880121")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_own",
        ).save(db)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[1].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        assert res.json()["updated"] is True
        assert fake.modify_calls[0]["expected_customer_id"] == "cus_test"

    async def test_paying_for_their_own_plan_leaves_the_inherited_one_to_end(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """The inherited subscription was set to end at the transfer. When the
        new owner's Checkout completes there is nothing more to stop."""
        tiers, sub = await self._inherited(db, test_user, "8880122")

        class _Ending(_FakeSupersedeStripe):
            def get_subscription(self, subscription_id):
                return {
                    "id": subscription_id,
                    "status": "active",
                    "cancel_at_period_end": subscription_id == "sub_previous_owner",
                }

        fake = _Ending({})
        monkeypatch.setattr(subscription_webhook, "get_stripe_service", lambda: fake)

        await subscription_webhook.process_stripe_event(
            db,
            {
                "type": "checkout.session.completed",
                "data": {
                    "object": {
                        "mode": "subscription",
                        "subscription": "sub_new_owner",
                        "metadata": {
                            "user_id": str(test_user.id),
                            "tier_id": str(tiers[1].id),
                            "billing_interval": "month",
                        },
                    }
                },
            },
        )

        assert fake.cancel_calls == []
        await db.refresh(sub)
        assert sub.stripe_subscription_id == "sub_new_owner"
        assert sub.tier_id == tiers[1].id
        assert sub.cancel_at_period_end is False


class TestOneSubscriptionPerCustomer:
    """ENG-1125: a checkout must not leave the customer with two subscriptions.

    Our row only learns of a subscription from the webhook, so it cannot be
    what decides whether to open another Checkout. Stripe is asked.
    """

    async def _owner(self, db, user, usdot):
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)
        await _seed_account(db, user.id)
        return await subscription_service.get_or_seed_tiers(db)

    async def test_a_subscription_already_paid_for_is_changed_not_duplicated(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """Paid in another tab, or seconds ago with the webhook still on its
        way: the row has nothing, Stripe has an active subscription."""
        tiers = await self._owner(db, test_user, "8880090")
        tiers[1].stripe_price_id = "price_t2"
        await tiers[1].save(db)
        fake = _FakeStripe()
        fake.stripe_subscriptions = [{"id": "sub_just_paid", "status": "active"}]
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[1].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        assert res.json() == {"url": None, "updated": True}
        assert fake.checkout_calls == []  # no second Checkout
        assert [c["subscription_id"] for c in fake.modify_calls] == ["sub_just_paid"]
        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.stripe_subscription_id == "sub_just_paid"
        assert sub.status == SubscriptionStatus.active
        assert sub.tier_id == tiers[1].id
        assert sub.started_at is not None

    async def test_a_past_due_subscription_at_stripe_is_adopted_as_past_due(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        tiers = await self._owner(db, test_user, "8880091")
        # The row was left "canceled" by an event that should not have applied.
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.canceled,
            stripe_subscription_id="sub_still_billing",
        ).save(db)
        fake = _FakeStripe()
        fake.stripe_subscriptions = [{"id": "sub_still_billing", "status": "past_due"}]
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[0].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        assert res.json()["updated"] is True
        assert fake.checkout_calls == []
        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.stripe_subscription_id == "sub_still_billing"
        assert sub.cancel_at_period_end is False

    async def test_leftovers_are_cancelled_and_open_sessions_expired(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        """An unpaid subscription, or a first payment never completed, is not a
        reason to refuse — but it must not sit beside the new one."""
        tiers = await self._owner(db, test_user, "8880092")
        fake = _FakeStripe()
        fake.stripe_subscriptions = [
            {"id": "sub_abandoned", "status": "incomplete"},
            {"id": "sub_unpaid", "status": "unpaid"},
        ]
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[0].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        assert res.json()["url"].startswith("https://checkout.stripe.test/")
        assert fake.cancel_calls == [("sub_abandoned", False), ("sub_unpaid", False)]
        assert fake.expired_for == ["cus_test"]
        assert len(fake.checkout_calls) == 1

    async def test_no_checkout_when_stripe_cannot_be_asked(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        tiers = await self._owner(db, test_user, "8880093")
        fake = _FakeStripe()
        fake.list_error = RuntimeError("stripe is down")
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[0].id, "terms_accepted": True},
        )

        assert res.status_code == 502
        assert fake.checkout_calls == []

    async def test_a_live_row_is_changed_without_asking_stripe_for_the_list(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        tiers = await self._owner(db, test_user, "8880094")
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_live",
        ).save(db)
        fake = _FakeStripe()
        fake.list_error = AssertionError("the row is live; no list call is needed")
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tiers[1].id, "terms_accepted": True},
        )

        assert res.status_code == 200
        assert [c["subscription_id"] for c in fake.modify_calls] == ["sub_live"]


class _FakeSupersedeStripe:
    """Stripe for a checkout.session.completed that replaces a live subscription."""

    configured = True

    def __init__(self, statuses: dict[str, str]):
        self._statuses = statuses
        self.cancel_calls: list[tuple[str, bool]] = []

    def get_subscription(self, subscription_id):
        return {"id": subscription_id, "status": self._statuses.get(subscription_id)}

    def cancel_subscription(self, subscription_id, *, at_period_end=True):
        self.cancel_calls.append((subscription_id, at_period_end))
        return {"id": subscription_id}


class TestInvoicePlanLine:
    """ENG-1137: an invoice is read by its plan line, not by its first line."""

    async def test_period_and_tier_come_from_the_plan_line(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8880114")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tiers[1].stripe_price_id = "price_tier_2"
        await tiers[1].save(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_plan_line",
        )
        await sub.save(db)

        await subscription_webhook.process_stripe_event(
            db,
            {
                "type": "invoice.payment_succeeded",
                "data": {
                    "object": {
                        "id": "in_catch_up_first",
                        "subscription": "sub_plan_line",
                        "amount_paid": 130_000,
                        "lines": {
                            "data": [
                                {
                                    # The one-off catch-up: a different period,
                                    # and no plan price.
                                    "amount": 30_000,
                                    "type": "invoiceitem",
                                    "proration": False,
                                    "period": {
                                        "start": 1_700_000_000,
                                        "end": 1_700_000_000,
                                    },
                                    "price": {"id": "price_one_off"},
                                },
                                {
                                    "amount": 100_000,
                                    "type": "subscription",
                                    "proration": False,
                                    "period": {
                                        "start": 1_700_000_000,
                                        "end": 1_702_592_000,
                                    },
                                    "price": {"id": "price_tier_2"},
                                },
                            ]
                        },
                    }
                },
            },
        )

        await db.refresh(sub)
        assert int(sub.current_period_end.replace(tzinfo=UTC).timestamp()) == (
            1_702_592_000
        )
        assert sub.tier_id == tiers[1].id


class TestSupersededSubscription:
    """ENG-1125: when two sessions were both paid, the app keeps the later
    subscription — the earlier one must stop renewing, not bill on unseen."""

    def _completed(self, user_id: int, tier_id: int, subscription_id: str) -> dict:
        return {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "mode": "subscription",
                    "subscription": subscription_id,
                    "metadata": {
                        "user_id": str(user_id),
                        "tier_id": str(tier_id),
                        "billing_interval": "month",
                    },
                }
            },
        }

    async def test_the_replaced_subscription_is_set_to_end(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880095")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_first",
        ).save(db)
        fake = _FakeSupersedeStripe({"sub_first": "active", "sub_second": "active"})
        monkeypatch.setattr(subscription_webhook, "get_stripe_service", lambda: fake)

        await subscription_webhook.process_stripe_event(
            db, self._completed(test_user.id, tiers[0].id, "sub_second")
        )

        assert fake.cancel_calls == [("sub_first", True)]
        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.stripe_subscription_id == "sub_second"

    async def test_an_ended_subscription_is_simply_replaced(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        """Re-subscribing after a cancellation replaces a dead id; there is
        nothing at Stripe to stop."""
        carrier = await _make_carrier(db, usdot="8880096")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.canceled,
            stripe_subscription_id="sub_ended",
        ).save(db)
        fake = _FakeSupersedeStripe({"sub_ended": "canceled"})
        monkeypatch.setattr(subscription_webhook, "get_stripe_service", lambda: fake)

        await subscription_webhook.process_stripe_event(
            db, self._completed(test_user.id, tiers[0].id, "sub_again")
        )

        assert fake.cancel_calls == []
        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.stripe_subscription_id == "sub_again"
        assert sub.status == SubscriptionStatus.active

    async def test_an_invoice_for_an_untracked_subscription_does_not_move_the_row(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8880097")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_tracked",
        ).save(db)

        await subscription_webhook.process_stripe_event(
            db,
            {
                "type": "invoice.payment_succeeded",
                "data": {
                    "object": {
                        "id": "in_duplicate",
                        "parent": {
                            "subscription_details": {
                                "subscription": "sub_duplicate",
                                "metadata": {"user_id": str(test_user.id)},
                            }
                        },
                        "amount_paid": 75000,
                        "lines": {"data": []},
                    }
                },
            },
        )

        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.stripe_subscription_id == "sub_tracked"


class TestPlanChangeInPlace:
    """Changing tier on a live subscription modifies it in place (one sub, prorated).

    Regression: previously every tier change opened a fresh Checkout, minting a
    second Stripe subscription and re-charging the full price.
    """

    async def test_change_tier_modifies_existing_sub_no_new_checkout(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880060")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1, tier3 = tiers[0], tiers[2]
        tier3.stripe_price_id = "price_t3"
        await tier3.save(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_live",
            scheduled_tier_id=tier3.id,  # a pending truck-count auto-upgrade
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"tier_id": tier3.id, "terms_accepted": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["url"] is None
        assert body["updated"] is True

        # No second subscription was created — the existing one was modified.
        assert fake.checkout_calls == []
        assert len(fake.modify_calls) == 1
        call = fake.modify_calls[0]
        assert call["subscription_id"] == "sub_live"
        assert call["price_id"] == "price_t3"
        assert call["proration_behavior"] == "create_prorations"

        # Local row reflects the new tier; the stale auto-upgrade was cleared.
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.tier_id == tier3.id
        assert refreshed.is_custom_price is False
        assert refreshed.scheduled_tier_id is None

    async def test_change_to_custom_plan_in_place(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880061")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=42_000
        )
        row = await subscription_service.get_custom_price(db, test_user.id)
        row.custom_stripe_price_id = "price_custom"
        await row.save(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_live2",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"custom": True, "terms_accepted": True},
        )
        assert res.status_code == 200
        assert res.json()["updated"] is True
        assert fake.checkout_calls == []
        assert len(fake.modify_calls) == 1
        call = fake.modify_calls[0]
        assert call["price_id"] == "price_custom"
        # Custom price is absolute — any prior discount coupon is cleared.
        assert call["coupon_id"] is None
        assert call["clear_discounts"] is True

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is True
        assert refreshed.tier_id is None

    async def test_custom_sub_not_auto_upgraded_on_truck_growth(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880062")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await _tractors(db, carrier.id, 200)  # far beyond every standard tier
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_custom_big",
            current_period_end=datetime.now(UTC) + timedelta(days=15),
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)
        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        # The custom plan is preserved — no upgrade scheduled despite 200 trucks.
        assert body["is_custom_price"] is True
        assert body["scheduled_change"] is None
        assert fake.modify_calls == []
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.scheduled_tier_id is None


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
        body = res.json()
        assert len(body) == 5
        # The admin read must expose the seeded annual price (regression: the
        # admin _tier_read dropped annual_price_cents → the editor showed $0).
        assert body[0]["annual_price_cents"] == 750_000

        res = await client.put(
            "/api/v1/admin/subscription/tiers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "tiers": [
                    {
                        "name": "Small",
                        "max_trucks": 10,
                        "price_cents": 50000,
                        "annual_price_cents": 500000,
                    },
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
        updated = res.json()
        assert [t["name"] for t in updated] == ["Small", "Big"]
        # The edited annual price round-trips back through the write + read.
        assert updated[0]["annual_price_cents"] == 500000

    async def test_an_edit_keeps_subscribers_on_their_tier(
        self, client: AsyncClient, db: AsyncSession, test_user, super_admin_token: str
    ):
        """ENG-1126: the page sends the catalog back with ids; a rename and a
        price change edit the same row, so the subscription stays attached."""
        headers = {"Authorization": f"Bearer {super_admin_token}"}
        catalog = (
            await client.get("/api/v1/admin/subscription/tiers", headers=headers)
        ).json()
        tier2 = catalog[1]
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier2["id"],
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_on_tier_2",
        )
        await sub.save(db)

        catalog[1] = {**tier2, "name": "Growth", "price_cents": 110_000}
        res = await client.put(
            "/api/v1/admin/subscription/tiers", headers=headers, json={"tiers": catalog}
        )

        assert res.status_code == 200
        saved = res.json()
        assert [t["id"] for t in saved] == [t["id"] for t in catalog]
        assert saved[1]["name"] == "Growth"
        assert saved[1]["price_cents"] == 110_000
        await db.refresh(sub)
        assert sub.tier_id == tier2["id"]

    async def test_a_removed_tier_with_subscribers_comes_back_switched_off(
        self, client: AsyncClient, db: AsyncSession, test_user, super_admin_token: str
    ):
        headers = {"Authorization": f"Bearer {super_admin_token}"}
        catalog = (
            await client.get("/api/v1/admin/subscription/tiers", headers=headers)
        ).json()
        tier3 = catalog[2]
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier3["id"],
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_on_tier_3",
        )
        await sub.save(db)

        res = await client.put(
            "/api/v1/admin/subscription/tiers",
            headers=headers,
            json={"tiers": [t for t in catalog if t["id"] != tier3["id"]]},
        )

        assert res.status_code == 200
        saved = res.json()
        assert len(saved) == 5
        assert saved[-1]["id"] == tier3["id"]
        assert saved[-1]["is_active"] is False
        await db.refresh(sub)
        assert sub.tier_id == tier3["id"]
        # Owners are no longer offered it.
        offered = await subscription_service.list_active_tiers(db)
        assert tier3["id"] not in [t.id for t in offered]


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


class TestAdminCustomPrice:
    async def test_non_super_admin_403(
        self, client: AsyncClient, test_token: str, test_user
    ):
        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_set_and_read_custom_price(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": 90_000,
                "custom_quarterly_price_cents": 270_000,
                "custom_annual_price_cents": 900_000,
            },
        )
        assert res.status_code == 200
        assert res.json()["custom_price_cents"] == 90_000

        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["custom_price_cents"] == 90_000
        assert body["custom_quarterly_price_cents"] == 270_000
        assert body["custom_annual_price_cents"] == 900_000

    async def test_clear_custom_price(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": 0,
                "custom_quarterly_price_cents": None,
                "custom_annual_price_cents": None,
            },
        )
        assert res.status_code == 200
        assert res.json()["custom_price_cents"] is None


class _FakeCancelStripe:
    configured = True

    def __init__(self, invoices: dict[str, dict] | None = None):
        self.refund_calls: list[dict] = []
        self.cancel_calls: list[dict] = []
        # Invoices as Stripe holds them, by id. One that is not here cannot be
        # read, and the refund falls back to what the payment row holds.
        self.invoices = invoices or {}

    def get_invoice(self, invoice_id):
        return self.invoices[invoice_id]

    def refund_payment_intent(
        self, *, payment_intent_id, amount_cents=None, idempotency_key=None
    ):
        self.refund_calls.append(
            {
                "payment_intent_id": payment_intent_id,
                "amount_cents": amount_cents,
                "idempotency_key": idempotency_key,
            }
        )
        return {"id": "re_fake", "amount": amount_cents, "status": "succeeded"}

    def cancel_subscription(self, subscription_id, *, at_period_end=True):
        self.cancel_calls.append(
            {"subscription_id": subscription_id, "at_period_end": at_period_end}
        )
        return {"id": subscription_id, "status": "canceled"}


class TestAdminCancelSubscription:
    """Super-admin cancels a subscription → immediate cancel + prorated refund."""

    async def test_cancel_refunds_unused_period_to_card(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8880070")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        now = datetime.now(UTC)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[2].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_cancel",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
        )
        await sub.save(db)
        # A paid charge covering the current 30-day period (2/3 unused).
        await subscription_service.record_payment(
            db,
            user_id=test_user.id,
            subscription_id=sub.id,
            tier_id=tiers[2].id,
            tier_name=tiers[2].name,
            amount_cents=150_000,
            status="paid",
            stripe_invoice_id="in_cancel",
            stripe_payment_intent_id="pi_cancel",
            period_start=now - timedelta(days=10),
            period_end=now + timedelta(days=20),
            paid_at=now - timedelta(days=10),
        )

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["refund_issued"] is True
        # ~2/3 of $1,500 = ~$1,000 (allow a small clock-skew tolerance).
        assert 99_900 <= body["refunded_cents"] <= 100_100

        # Refund hit the stored PaymentIntent for the prorated amount; the sub was
        # canceled immediately (not at period end).
        assert len(fake.refund_calls) == 1
        assert fake.refund_calls[0]["payment_intent_id"] == "pi_cancel"
        assert fake.refund_calls[0]["amount_cents"] == body["refunded_cents"]
        assert len(fake.cancel_calls) == 1
        assert fake.cancel_calls[0]["at_period_end"] is False

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"

        # A "refunded" row was appended to payment history.
        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        refunded = [p for p in payments if p.status == "refunded"]
        assert len(refunded) == 1
        assert refunded[0].amount_cents == body["refunded_cents"]

        # The owner was notified of the cancellation + refund.
        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.type == NotificationType.subscription_canceled,
                )
            )
        ).all()
        assert len(notes) == 1

    async def _paid_period(
        self, db, user, usdot, *, amount_cents, invoice_id, payment_intent_id=None
    ):
        """A live subscription 10 days into a paid 30-day period (2/3 unused)."""
        carrier = await _make_carrier(db, usdot=usdot)
        await give_carrier_access(db, user, carrier)
        await _seed_account(db, user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        now = datetime.now(UTC)
        sub = CarrierSubscription(
            user_id=user.id,
            tier_id=tiers[2].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id=f"sub_{invoice_id}",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
        )
        await sub.save(db)
        payment = await subscription_service.record_payment(
            db,
            user_id=user.id,
            subscription_id=sub.id,
            tier_id=tiers[2].id,
            tier_name=tiers[2].name,
            amount_cents=amount_cents,
            status="paid",
            stripe_invoice_id=invoice_id,
            stripe_payment_intent_id=payment_intent_id,
            period_start=now - timedelta(days=10),
            period_end=now + timedelta(days=20),
            paid_at=now - timedelta(days=10),
        )
        return sub, payment

    def _use(self, monkeypatch, fake) -> None:
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

    async def test_refund_finds_the_payment_the_webhook_did_not_record(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        """ENG-1137: newer Stripe invoices carry no payment_intent, so the
        payment row has none. The refund used to find "nothing refundable",
        cancel anyway and report refund_issued=false."""
        _sub, payment = await self._paid_period(
            db, test_user, "8880110", amount_cents=150_000, invoice_id="in_new_shape"
        )
        fake = _FakeCancelStripe(
            invoices={
                "in_new_shape": {
                    "id": "in_new_shape",
                    "payments": {
                        "data": [
                            {
                                "status": "paid",
                                "payment": {"payment_intent": "pi_found"},
                            }
                        ]
                    },
                    "lines": {"data": []},
                }
            }
        )
        self._use(monkeypatch, fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert res.status_code == 200
        body = res.json()
        assert body["refund_issued"] is True
        assert 99_900 <= body["refunded_cents"] <= 100_100
        assert fake.refund_calls[0]["payment_intent_id"] == "pi_found"
        await db.refresh(payment)
        assert payment.stripe_payment_intent_id == "pi_found"

    async def test_nothing_is_cancelled_when_the_payment_cannot_be_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        sub, _payment = await self._paid_period(
            db, test_user, "8880111", amount_cents=150_000, invoice_id="in_no_payment"
        )
        fake = _FakeCancelStripe(
            invoices={"in_no_payment": {"id": "in_no_payment", "lines": {"data": []}}}
        )
        self._use(monkeypatch, fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert res.status_code == 409
        assert "Nothing was cancelled" in res.json()["detail"]
        assert fake.refund_calls == []
        assert fake.cancel_calls == []
        await db.refresh(sub)
        assert sub.status == SubscriptionStatus.active

    async def test_the_same_subscription_can_still_be_cancelled_without_a_refund(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        await self._paid_period(
            db, test_user, "8880112", amount_cents=150_000, invoice_id="in_no_payment"
        )
        fake = _FakeCancelStripe(
            invoices={"in_no_payment": {"id": "in_no_payment", "lines": {"data": []}}}
        )
        self._use(monkeypatch, fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"refund": False},
        )

        assert res.status_code == 200
        assert res.json()["refund_issued"] is False
        assert len(fake.cancel_calls) == 1

    async def test_refund_leaves_out_the_one_off_catch_up(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        """The first invoice also collected $300 for use before subscribing.
        Those days were used; only the plan's unused time is given back."""
        await self._paid_period(
            db,
            test_user,
            "8880113",
            amount_cents=180_000,
            invoice_id="in_first",
            payment_intent_id="pi_first",
        )
        fake = _FakeCancelStripe(
            invoices={
                "in_first": {
                    "id": "in_first",
                    "lines": {
                        "data": [
                            {
                                "amount": 30_000,
                                "parent": {
                                    "type": "invoice_item_details",
                                    "invoice_item_details": {},
                                },
                            },
                            {
                                "amount": 150_000,
                                "parent": {
                                    "type": "subscription_item_details",
                                    "subscription_item_details": {"proration": False},
                                },
                            },
                        ]
                    },
                }
            }
        )
        self._use(monkeypatch, fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert res.status_code == 200
        # 2/3 of the $1,500 plan, not of the $1,800 invoice.
        assert 99_900 <= res.json()["refunded_cents"] <= 100_100
        assert fake.refund_calls[0]["payment_intent_id"] == "pi_first"

    async def test_cancel_without_refund_keeps_the_charge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        """``refund: false`` cancels just as immediately but returns nothing."""
        carrier = await _make_carrier(db, usdot="8880074")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        now = datetime.now(UTC)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[2].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_keep",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
        )
        await sub.save(db)
        # The same refundable charge the refund test cancels against.
        await subscription_service.record_payment(
            db,
            user_id=test_user.id,
            subscription_id=sub.id,
            tier_id=tiers[2].id,
            tier_name=tiers[2].name,
            amount_cents=150_000,
            status="paid",
            stripe_invoice_id="in_keep",
            stripe_payment_intent_id="pi_keep",
            period_start=now - timedelta(days=10),
            period_end=now + timedelta(days=20),
            paid_at=now - timedelta(days=10),
        )

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"refund": False},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["refund_issued"] is False
        assert body["refunded_cents"] == 0

        # No refund reached Stripe, but the subscription was still canceled now.
        assert fake.refund_calls == []
        assert len(fake.cancel_calls) == 1
        assert fake.cancel_calls[0]["at_period_end"] is False
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"

        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        assert [p.status for p in payments] == ["paid"]

        # The owner hears about the cancellation, with no refund promised.
        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.type == NotificationType.subscription_canceled,
                )
            )
        ).all()
        assert len(notes) == 1
        assert "refund" not in notes[0].message

        # The audit trail records that the admin chose not to refund.
        entry = (
            await db.exec(
                select(AuditLog).where(
                    AuditLog.action == "subscription.canceled",
                    AuditLog.target_id == str(sub.id),
                )
            )
        ).one()
        assert entry.metadata_["refund_requested"] is False

    async def test_cancel_reopens_select_plan_onboarding_step(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        """Cancelling re-opens the plan step so onboarding chases a re-subscribe."""
        carrier = await _make_carrier(db, usdot="8880073")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        # Onboarding finished earlier, with the plan step marked complete.
        state = CarrierOnboardingState(
            client_id=carrier.id,
            completed_steps=[
                OnboardingStep.connect_carrier.value,
                OnboardingStep.select_plan.value,
            ],
            skipped_steps=[],
            completed_at=datetime.now(UTC),
        )
        await state.save(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_reopen",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200

        refreshed = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).first()
        await db.refresh(refreshed)
        # The plan step is re-opened; onboarding is no longer marked complete.
        assert OnboardingStep.select_plan.value not in refreshed.completed_steps
        assert OnboardingStep.connect_carrier.value in refreshed.completed_steps
        assert refreshed.completed_at is None
        assert refreshed.current_step == OnboardingStep.select_plan.value

    async def test_cancel_without_paid_charge_cancels_without_refund(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8880071")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_norefund",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["refund_issued"] is False
        assert body["refunded_cents"] == 0
        assert fake.refund_calls == []
        assert len(fake.cancel_calls) == 1
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"

    async def test_cancel_already_canceled_conflicts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8880072")
        await give_carrier_access(db, test_user, carrier)
        sub = CarrierSubscription(
            user_id=test_user.id,
            status=SubscriptionStatus.canceled,
            stripe_subscription_id="sub_dead",
        )
        await sub.save(db)
        monkeypatch.setattr(
            admin_sub_ep, "get_stripe_service", lambda: _FakeCancelStripe()
        )
        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 409

    async def test_cancel_requires_super_admin(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token
    ):
        res = await client.post(
            f"/api/v1/admin/subscription/clients/{test_user.id}/cancel",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403


class TestInviteCustomPrice:
    async def test_invite_user_stores_custom_price(
        self, client: AsyncClient, db: AsyncSession, super_admin_token: str
    ):
        res = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "email": "client-custom@example.com",
                "first_name": "Client",
                "role": "user",
                "custom_price_cents": 90_000,
                "custom_annual_price_cents": 900_000,
            },
        )
        assert res.status_code == 200
        new_user_id = res.json()["id"]
        row = await subscription_service.get_custom_price(db, new_user_id)
        assert row is not None
        assert row.custom_price_cents == 90_000
        assert row.custom_annual_price_cents == 900_000

    async def test_invite_non_user_role_ignores_custom_price(
        self, client: AsyncClient, db: AsyncSession, super_admin_token: str
    ):
        res = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "email": "manager-custom@example.com",
                "first_name": "Manager",
                # "manager" is retired and rejected outright; "admin" exercises
                # the same "non-user role ignores custom price" behavior.
                "role": "admin",
                "custom_price_cents": 90_000,
            },
        )
        assert res.status_code == 200
        row = await subscription_service.get_custom_price(db, res.json()["id"])
        assert row is None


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


class _FakeCheckoutStripe:
    """Minimal Stripe for checkout.session.completed (period fetch returns empty)."""

    configured = True

    def get_subscription(self, subscription_id):
        return {}


class TestCustomPriceWebhook:
    async def test_checkout_completed_marks_custom(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8880070")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.get_or_create_subscription(db, test_user.id)
        monkeypatch.setattr(
            subscription_webhook, "get_stripe_service", lambda: _FakeCheckoutStripe()
        )

        event = {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "mode": "subscription",
                    "subscription": "sub_custom_wh",
                    "metadata": {
                        "user_id": str(test_user.id),
                        "custom": "1",
                        "billing_interval": "month",
                    },
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        sub = await subscription_service.get_subscription(db, test_user.id)
        assert sub.is_custom_price is True
        assert sub.tier_id is None
        assert str(sub.status) == "active"

    async def test_invoice_paid_records_custom_plan(self, db: AsyncSession, test_user):
        carrier = await _make_carrier(db, usdot="8880071")
        await give_carrier_access(db, test_user, carrier)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_custom_inv",
        )
        await sub.save(db)

        event = {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_custom",
                    "subscription": "sub_custom_inv",
                    "amount_paid": 90_000,
                    "status_transitions": {"paid_at": 1_700_000_000},
                    "lines": {"data": [{"period": {"start": 1, "end": 2}}]},
                    "total_discount_amounts": [],
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        assert len(payments) == 1
        assert payments[0].tier_name == "Custom plan"
        assert payments[0].tier_id is None
        assert payments[0].amount_cents == 90_000
        # Still custom, no tier reconciled onto it.
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is True
        assert refreshed.tier_id is None

    async def test_invoice_relabels_after_switch_from_custom_to_tier(
        self, db: AsyncSession, test_user
    ):
        # A client switched from the custom plan to Tier 1; the Tier-1 invoice
        # must be labeled "Tier 1" even if is_custom_price is momentarily stale
        # (e.g. invoice.paid raced ahead of checkout.session.completed).
        carrier = await _make_carrier(db, usdot="8880072")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]
        tier1.stripe_price_id = "price_t1_switch"
        await tier1.save(db)

        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,  # stale flag from the custom era
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_switch",
        )
        await sub.save(db)

        event = {
            "type": "invoice.payment_succeeded",
            "data": {
                "object": {
                    "id": "in_switch",
                    "subscription": "sub_switch",
                    "amount_paid": 75_000,
                    "status_transitions": {"paid_at": 1_700_000_000},
                    "lines": {
                        "data": [
                            {
                                "period": {"start": 1, "end": 2},
                                "price": {"id": "price_t1_switch"},
                            }
                        ]
                    },
                    "total_discount_amounts": [],
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        payments = await subscription_service.list_payments(db, user_id=test_user.id)
        assert len(payments) == 1
        assert payments[0].tier_name == "Tier 1"
        # The stale custom flag was corrected from the billed price.
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is False
        assert refreshed.tier_id == tier1.id


class TestSubscriptionFeatureFlag:
    """APP_SUBSCRIPTION_ENABLED gates the whole subscription surface."""

    async def test_owner_subscription_404s_when_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
        monkeypatch,
    ):
        """Owner subscription routes 404 (feature invisible) when off."""
        import src.settings as settings_module

        carrier = await _make_carrier(db)
        await give_carrier_access(db, test_user, carrier)
        real_settings = settings_module.get_settings()
        monkeypatch.setattr(real_settings, "SUBSCRIPTION_ENABLED", False)
        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 404

    async def test_admin_tiers_404_when_disabled(
        self,
        client: AsyncClient,
        super_admin_user,
        super_admin_token: str,
        monkeypatch,
    ):
        """Super-admin tier management 404s when the feature is off."""
        import src.settings as settings_module

        real_settings = settings_module.get_settings()
        monkeypatch.setattr(real_settings, "SUBSCRIPTION_ENABLED", False)
        res = await client.get(
            "/api/v1/admin/subscription/tiers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 404

    async def test_stripe_webhook_404s_when_disabled(
        self, client: AsyncClient, monkeypatch
    ):
        """The Stripe subscription webhook is not reachable when off."""
        import src.settings as settings_module

        real_settings = settings_module.get_settings()
        monkeypatch.setattr(real_settings, "SUBSCRIPTION_ENABLED", False)
        res = await client.post("/api/v1/webhooks/stripe", content=b"{}")
        assert res.status_code == 404


# ---------------------------------------------------------------------------
# Admin client list — pagination + filters + billing totals
# ---------------------------------------------------------------------------
class TestAdminClientList:
    async def test_non_super_admin_403(self, client: AsyncClient, test_token: str):
        res = await client.get(
            "/api/v1/admin/subscription/clients",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 403

    async def test_lists_owner_with_billing_totals(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881001")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await subscription_service.set_discount(db, test_user.id, discount_cents=5_000)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            billing_interval="month",
            status=SubscriptionStatus.active,
        )
        await sub.save(db)
        # A paid charge → lifetime collected.
        await subscription_service.record_payment(
            db,
            user_id=test_user.id,
            subscription_id=sub.id,
            tier_id=tiers[0].id,
            tier_name=tiers[0].name,
            amount_cents=70_000,
            status="paid",
            stripe_invoice_id="in_1",
        )

        res = await client.get(
            "/api/v1/admin/subscription/clients",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert set(body) >= {"items", "total", "page", "size", "pages"}
        row = next(r for r in body["items"] if r["user_id"] == test_user.id)
        assert row["status"] == "active"
        assert row["discount_active"] is True
        assert row["base_price_cents"] == 75_000
        # MRR = monthly list price minus the active per-month discount.
        assert row["current_mrr_cents"] == 70_000
        assert row["total_collected_cents"] == 70_000

    async def test_refills_a_missing_renew_date_from_stripe(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8881009")
        await give_carrier_access(db, test_user, carrier)
        sub = CarrierSubscription(
            user_id=test_user.id,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_lost_period",
        )
        await sub.save(db)
        now = datetime.now(UTC)
        period_end = int((now + timedelta(days=20)).timestamp())
        fetched: list[str] = []

        class _PeriodStripe:
            configured = True

            def get_subscription(self, subscription_id):
                fetched.append(subscription_id)
                return {
                    "items": {
                        "data": [
                            {
                                "current_period_start": int(now.timestamp()),
                                "current_period_end": period_end,
                            }
                        ]
                    }
                }

        monkeypatch.setattr(
            subscription_webhook, "get_stripe_service", lambda: _PeriodStripe()
        )
        headers = {"Authorization": f"Bearer {super_admin_token}"}

        res = await client.get("/api/v1/admin/subscription/clients", headers=headers)
        assert res.status_code == 200
        row = next(r for r in res.json()["items"] if r["user_id"] == test_user.id)
        assert row["current_period_end"] is not None
        assert fetched == ["sub_lost_period"]

        # Repaired rows no longer qualify — the next load makes no Stripe call.
        res = await client.get("/api/v1/admin/subscription/clients", headers=headers)
        assert res.status_code == 200
        assert fetched == ["sub_lost_period"]

    async def test_filters_and_search(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881002")
        await give_carrier_access(db, test_user, carrier)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=30),
        )
        headers = {"Authorization": f"Bearer {super_admin_token}"}

        # has_free_use → the owner is present and flagged active.
        res = await client.get(
            "/api/v1/admin/subscription/clients?has_free_use=true", headers=headers
        )
        items = res.json()["items"]
        row = next(r for r in items if r["user_id"] == test_user.id)
        assert row["free_use_active"] is True

        # has_discount → excluded (no discount configured).
        res = await client.get(
            "/api/v1/admin/subscription/clients?has_discount=true", headers=headers
        )
        assert all(r["user_id"] != test_user.id for r in res.json()["items"])

        # Search by email hits; a nonsense query returns nothing.
        res = await client.get(
            f"/api/v1/admin/subscription/clients?q={test_user.email}", headers=headers
        )
        assert any(r["user_id"] == test_user.id for r in res.json()["items"])
        res = await client.get(
            "/api/v1/admin/subscription/clients?q=zzz-no-such-owner", headers=headers
        )
        assert res.json()["total"] == 0


class TestAdminClientConfig:
    async def test_set_and_read_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881010")
        await give_carrier_access(db, test_user, carrier)
        headers = {"Authorization": f"Bearer {super_admin_token}"}
        payload = {
            "discount_cents": 10_000,
            "discount_start_at": "2026-07-01T00:00:00Z",
            "discount_end_at": "2026-12-01T00:00:00Z",
            "custom_price_cents": 90_000,
            "custom_annual_price_cents": 900_000,
            "free_use_start_at": "2026-07-01T00:00:00Z",
            "free_use_end_at": "2026-08-01T00:00:00Z",
            "note": "vip",
        }
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers=headers,
            json=payload,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["discount_cents"] == 10_000
        assert body["custom_price_cents"] == 90_000
        assert body["free_use_start_at"] is not None

        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers=headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["custom_annual_price_cents"] == 900_000
        assert body["discount_end_at"] is not None
        assert body["note"] == "vip"


class TestFreeUsePeriod:
    async def test_free_use_surfaced_on_subscription_and_me(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881020")
        await give_carrier_access(db, test_user, carrier)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=10),
        )
        headers = {"Authorization": f"Bearer {test_token}"}

        res = await client.get("/api/v1/users/me/billing/subscription", headers=headers)
        assert res.status_code == 200
        assert res.json()["free_use"]["active"] is True

        res = await client.get("/api/v1/users/me", headers=headers)
        assert res.status_code == 200
        assert res.json()["free_use"]["active"] is True

    async def test_free_use_inactive_when_expired(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881021")
        await give_carrier_access(db, test_user, carrier)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=30),
            end_at=now - timedelta(days=1),
        )
        res = await client.get(
            "/api/v1/users/me", headers={"Authorization": f"Bearer {test_token}"}
        )
        assert res.json()["free_use"]["active"] is False

    async def test_free_use_on_me_reflects_owner_for_delegate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
    ):
        """A delegate (admin + billing_manager on the owner's carrier) must read
        the OWNER's free-use window on /me — the window lives on the owner's
        client_discounts row, so keying it on the delegate's own id would leave
        free_use inactive and wrongly bounce them to the onboarding plan step."""
        owner = await _make_user(db, "freeuse-owner@example.com")
        carrier = await _make_carrier(db, usdot="8881030")
        await give_carrier_access(db, owner, carrier)  # owner + owner_id
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            owner.id,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=10),
        )
        # test_user is a non-owner granted BOTH roles on the owner's carrier.
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_admin")
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")

        res = await client.get(
            "/api/v1/users/me", headers={"Authorization": f"Bearer {test_token}"}
        )
        assert res.status_code == 200
        assert res.json()["free_use"]["active"] is True

    async def test_free_use_on_me_inactive_for_non_delegate_member(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
    ):
        """A member WITHOUT the admin+billing_manager combo has no billing
        authority, so free_use stays inactive even if the owner has a window
        (they never reach the owner's row)."""
        owner = await _make_user(db, "freeuse-owner2@example.com")
        carrier = await _make_carrier(db, usdot="8881031")
        await give_carrier_access(db, owner, carrier)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            owner.id,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=10),
        )
        # Only ONE of the two required roles → not a billing delegate.
        await _assign_carrier_role(db, test_user, carrier.id, "billing_manager")

        res = await client.get(
            "/api/v1/users/me", headers={"Authorization": f"Bearer {test_token}"}
        )
        assert res.status_code == 200
        assert res.json()["free_use"]["active"] is False


class _FakeDiscountSyncStripe:
    configured = True

    def __init__(self):
        self.ensure_coupon_calls: list[int] = []
        self.discount_calls: list[dict] = []

    def ensure_coupon(self, *, amount_off_cents, name=None):
        self.ensure_coupon_calls.append(amount_off_cents)
        return "coupon_fake"

    def set_subscription_discount(self, *, subscription_id, coupon_id):
        self.discount_calls.append(
            {"subscription_id": subscription_id, "coupon_id": coupon_id}
        )
        return {"id": subscription_id}

    def ensure_price(self, *, tier_name, unit_amount_cents, interval="month"):
        return f"price_{interval}"

    def modify_subscription_price(self, **kwargs):
        return {"id": kwargs.get("subscription_id")}


class TestDiscountPeriodStripeSync:
    async def test_coupon_applied_then_cleared_across_window(
        self,
        db: AsyncSession,
        test_user,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8881030")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        now = datetime.now(UTC)
        await subscription_service.set_discount(
            db,
            test_user.id,
            discount_cents=5_000,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=30),
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_sync",
        )
        await sub.save(db)

        fake = _FakeDiscountSyncStripe()
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        # In-window → the coupon is applied and the marker records it.
        await sb_billing.evaluate_and_sync(db, sub)
        assert fake.ensure_coupon_calls == [5_000]
        assert fake.discount_calls[-1]["coupon_id"] == "coupon_fake"
        assert sub.discount_synced_cents == 5_000

        # Idempotent — no window change means no further Stripe call.
        await sb_billing.evaluate_and_sync(db, sub)
        assert len(fake.discount_calls) == 1

        # Expire the window → the coupon is cleared, marker back to 0.
        await subscription_service.set_discount(
            db,
            test_user.id,
            discount_cents=5_000,
            start_at=now - timedelta(days=30),
            end_at=now - timedelta(days=1),
        )
        await sb_billing.evaluate_and_sync(db, sub)
        assert fake.discount_calls[-1]["coupon_id"] is None
        assert sub.discount_synced_cents == 0


class TestConfigClearsCustomPrice:
    """Clearing the custom price an active custom sub is on cancels + refunds it."""

    async def test_clearing_custom_price_cancels_active_custom_sub(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8881040")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        now = datetime.now(UTC)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_custom_clear",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
        )
        await sub.save(db)
        await subscription_service.record_payment(
            db,
            user_id=test_user.id,
            subscription_id=sub.id,
            tier_id=None,
            tier_name="Custom plan",
            amount_cents=90_000,
            status="paid",
            stripe_invoice_id="in_cc",
            stripe_payment_intent_id="pi_cc",
            period_start=now - timedelta(days=10),
            period_end=now + timedelta(days=20),
            paid_at=now - timedelta(days=10),
        )

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 0,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is True
        assert body["refunded_cents"] > 0
        assert body["custom_price_cents"] is None

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"
        assert len(fake.cancel_calls) == 1
        assert fake.cancel_calls[0]["at_period_end"] is False

        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.type == NotificationType.subscription_canceled,
                )
            )
        ).all()
        assert len(notes) == 1

    async def test_clearing_other_interval_does_not_cancel(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # Sub is on the MONTHLY custom price; clearing only the ANNUAL custom
        # price must not cancel it.
        carrier = await _make_carrier(db, usdot="8881041")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, annual_cents=900_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_keep_monthly",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 90_000,
                "custom_annual_price_cents": 0,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        assert res.json()["canceled_subscription"] is False
        assert len(fake.cancel_calls) == 0
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "active"

    async def test_clearing_custom_price_without_active_sub_no_cancel(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
    ):
        carrier = await _make_carrier(db, usdot="8881042")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 0,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is False
        assert body["custom_price_cents"] is None

    async def test_changing_custom_price_reprices_active_sub_in_place(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # An active custom sub whose monthly price changes 90k → 95k is re-priced
        # in place (modify_subscription_price, prorated) — not canceled.
        carrier = await _make_carrier(db, usdot="8881043")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_reprice",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 95_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["repriced_subscription"] is True
        assert body["canceled_subscription"] is False
        assert body["custom_price_cents"] == 95_000

        # The live Stripe subscription was modified with NO proration — the period
        # they already paid for is untouched and the new amount first bills on the
        # next invoice — a fresh Price was minted, and the sub stays active.
        assert len(fake.modify_calls) == 1
        assert fake.modify_calls[0]["proration_behavior"] == "none"
        assert {
            "tier_name": "Custom plan",
            "unit_amount_cents": 95_000,
            "interval": "month",
        } in fake.ensure_price_calls
        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "active"

        # The owner is told the new amount and when it starts.
        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.type
                    == NotificationType.subscription_price_changed,
                )
            )
        ).all()
        assert len(notes) == 1

    async def test_setting_custom_price_switches_tier_sub_and_drops_upgrade(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # A client on a standard tier — with a truck-count upgrade already
        # scheduled — is moved onto a newly-set custom price straight away, and
        # the pending upgrade is dropped (a custom price ignores truck count).
        carrier = await _make_carrier(db, usdot="8881045")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1, tier2 = tiers[0], tiers[1]
        now = datetime.now(UTC)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            is_custom_price=False,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_tier_to_custom",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
            scheduled_tier_id=tier2.id,
            scheduled_change_at=now + timedelta(days=20),
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 60_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["switched_to_custom"] is True
        assert body["repriced_subscription"] is True
        assert body["canceled_subscription"] is False

        assert len(fake.modify_calls) == 1
        assert fake.modify_calls[0]["proration_behavior"] == "none"
        assert fake.modify_calls[0]["clear_discounts"] is True
        assert {
            "tier_name": "Custom plan",
            "unit_amount_cents": 60_000,
            "interval": "month",
        } in fake.ensure_price_calls

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is True
        assert refreshed.tier_id is None
        assert refreshed.scheduled_tier_id is None
        assert refreshed.scheduled_change_at is None
        assert str(refreshed.status) == "active"

        # And the tier they came off is named in the notice they receive.
        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == test_user.id,
                    UserNotification.type
                    == NotificationType.subscription_price_changed,
                )
            )
        ).all()
        assert len(notes) == 1
        assert tier1.name in notes[0].message

    async def test_custom_price_ignored_without_live_subscription(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # No live Stripe subscription — the price is only offered, nothing is
        # pushed to Stripe.
        carrier = await _make_carrier(db, usdot="8881046")
        await give_carrier_access(db, test_user, carrier)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 60_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        assert res.json()["repriced_subscription"] is False
        assert res.json()["switched_to_custom"] is False
        assert len(fake.modify_calls) == 0

    async def test_negative_custom_price_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
    ):
        # A price must be positive, or 0 to clear it — a negative is a typo and
        # must never be read as "clear" (which would cancel a subscribed client).
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": -1000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 422

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": -1,
                "custom_quarterly_price_cents": None,
                "custom_annual_price_cents": None,
            },
        )
        assert res.status_code == 422

    async def test_unchanged_custom_price_does_not_reprice(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # Re-saving the SAME custom price must not touch Stripe.
        carrier = await _make_carrier(db, usdot="8881044")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_same",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 90_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        assert res.json()["repriced_subscription"] is False
        assert len(fake.modify_calls) == 0

    async def test_unrelated_save_does_not_push_a_stale_offer_onto_a_tier_sub(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # A client on a standard tier whose row already carries an old custom
        # offer.  The drawer is a full replace and echoes that offer back on
        # every save, so editing an unrelated field must NOT migrate them onto
        # it — that would drop their tier, their tier coupon and any pending
        # truck-count upgrade.
        carrier = await _make_carrier(db, usdot="8881047")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=70_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            is_custom_price=False,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_stale_offer",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 70_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
                "min_balance_cents": -25_000,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["switched_to_custom"] is False
        assert body["repriced_subscription"] is False
        assert body["min_balance_cents"] == -25_000
        assert len(fake.modify_calls) == 0

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is False
        assert refreshed.tier_id == tiers[0].id

    async def test_changing_the_offer_still_switches_a_tier_sub(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # The other half of the guard above: an actual change to the stored
        # amount still moves the tier client onto the custom price.
        carrier = await _make_carrier(db, usdot="8881048")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=70_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            is_custom_price=False,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_offer_changed",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 75_000,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        assert res.json()["switched_to_custom"] is True
        assert len(fake.modify_calls) == 1

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is True
        assert refreshed.tier_id is None

    async def test_partial_body_omitting_custom_price_leaves_live_sub_untouched(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # Regression: a partial body that never mentions the custom-price fields
        # (e.g. one that only touches an unrelated field) must NOT be read as
        # "clear the offer" — that would cancel + refund a live custom
        # subscription as a side effect of an unrelated edit.
        carrier = await _make_carrier(db, usdot="8881049")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_partial_body",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"min_balance_cents": -25_000},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is False
        assert body["refunded_cents"] == 0
        assert body["custom_price_cents"] == 90_000
        assert body["min_balance_cents"] == -25_000
        assert len(fake.cancel_calls) == 0
        assert len(fake.refund_calls) == 0

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "active"
        row = await subscription_service.get_discount(db, test_user.id)
        assert row.custom_price_cents == 90_000

    async def test_explicit_null_custom_price_still_cancels(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # An explicit ``null`` on the field the live sub is billed on keeps
        # today's behaviour: it still cancels + refunds.
        carrier = await _make_carrier(db, usdot="8881050")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_explicit_null",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": None,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is True
        assert body["custom_price_cents"] is None
        assert len(fake.cancel_calls) == 1

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"

    async def test_explicit_zero_custom_price_still_cancels(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # An explicit ``0`` on the field the live sub is billed on also keeps
        # today's behaviour: it still cancels + refunds.
        carrier = await _make_carrier(db, usdot="8881051")
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_explicit_zero",
        )
        await sub.save(db)

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "discount_cents": 0,
                "custom_price_cents": 0,
                "custom_annual_price_cents": None,
                "free_use_start_at": None,
                "free_use_end_at": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is True
        assert body["custom_price_cents"] is None
        assert len(fake.cancel_calls) == 1

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"


class TestAdminCustomPriceEndpointApplies:
    """The standalone PUT /custom-price shares the config drawer's contract."""

    async def test_partial_body_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
    ):
        # All three amounts are required: an omitted key must never be read as
        # "clear", which for the interval a client is billed on would cancel and
        # refund their subscription.
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"custom_price_cents": 80_000},
        )
        assert res.status_code == 422

    async def test_setting_a_price_switches_a_tier_sub(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, usdot="8881049")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            is_custom_price=False,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_ep_switch",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": 65_000,
                "custom_quarterly_price_cents": None,
                "custom_annual_price_cents": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["switched_to_custom"] is True
        assert body["repriced_subscription"] is True
        assert len(fake.modify_calls) == 1
        assert fake.modify_calls[0]["proration_behavior"] == "none"

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is True
        assert refreshed.tier_id is None

    async def test_unrelated_interval_save_leaves_a_tier_sub_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # Re-sending the stored monthly offer while setting an annual one must
        # not push the (unchanged) monthly amount onto their tier subscription.
        carrier = await _make_carrier(db, usdot="8881050")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=70_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tiers[0].id,
            is_custom_price=False,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_ep_untouched",
        )
        await sub.save(db)

        fake = _FakeStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": 70_000,
                "custom_quarterly_price_cents": None,
                "custom_annual_price_cents": 700_000,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["switched_to_custom"] is False
        assert body["repriced_subscription"] is False
        assert len(fake.modify_calls) == 0

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert refreshed.is_custom_price is False
        assert refreshed.tier_id == tiers[0].id

    async def test_explicit_null_on_the_billed_interval_cancels(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token,
        monkeypatch,
    ):
        # Clearing is still available — it just has to be said explicitly.
        carrier = await _make_carrier(db, usdot="8881051")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        now = datetime.now(UTC)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=None,
            is_custom_price=True,
            billing_interval="month",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_ep_clear",
            current_period_start=now - timedelta(days=10),
            current_period_end=now + timedelta(days=20),
        )
        await sub.save(db)
        await subscription_service.record_payment(
            db,
            user_id=test_user.id,
            subscription_id=sub.id,
            tier_id=None,
            tier_name="Custom plan",
            amount_cents=90_000,
            status="paid",
            stripe_invoice_id="in_ep",
            stripe_payment_intent_id="pi_ep",
            period_start=now - timedelta(days=10),
            period_end=now + timedelta(days=20),
            paid_at=now - timedelta(days=10),
        )

        fake = _FakeCancelStripe()
        monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/custom-price",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "custom_price_cents": None,
                "custom_quarterly_price_cents": None,
                "custom_annual_price_cents": None,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["canceled_subscription"] is True
        assert body["refunded_cents"] > 0

        refreshed = await subscription_service.get_subscription(db, test_user.id)
        assert str(refreshed.status) == "canceled"


class TestLapsedFreeUseCatchup:
    """Days used after a free period lapsed are collected once at Checkout.

    Free use ends Aug 5, they subscribe Aug 10 → the subscription runs Aug 10 →
    Sep 10 (Stripe's natural cycle, untouched) and the session carries an extra
    one-time line for those 5 days, so the gap isn't given away and no billing
    anchor is moved on an already-invoiced subscription.
    """

    async def test_checkout_adds_a_one_time_line_for_the_unpaid_days(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8881220")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=40),
            end_at=now - timedelta(days=10),
        )
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "month",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200

        call = fake.checkout_calls[0]
        expected = subscription_service.lapsed_use_charge_cents(
            now - timedelta(days=10), unit_amount_cents=tier1.price_cents
        )
        # ~10 days of a ~31-day period, and the label names the window billed.
        assert expected > 0
        assert call["one_time_amount_cents"] == expected
        assert call["one_time_label"].startswith("Platform use ")
        assert call["metadata"]["catchup_cents"] == str(expected)

    async def test_catchup_is_priced_net_of_the_discount(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        # The session coupon comes off the combined total, so pricing the
        # catch-up at the discounted rate is what makes the arithmetic land.
        carrier = await _make_carrier(db, usdot="8881221")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=40),
            end_at=now - timedelta(days=10),
        )
        await subscription_service.set_discount(db, test_user.id, discount_cents=10_000)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "month",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200

        gross = subscription_service.lapsed_use_charge_cents(
            now - timedelta(days=10), unit_amount_cents=tier1.price_cents
        )
        net = subscription_service.lapsed_use_charge_cents(
            now - timedelta(days=10),
            unit_amount_cents=tier1.price_cents - 10_000,
        )
        assert fake.checkout_calls[0]["one_time_amount_cents"] == net
        assert net < gross

    async def test_no_catchup_without_a_lapsed_free_period(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        # No free-use window at all, and one still running: plan price only.
        carrier = await _make_carrier(db, usdot="8881222")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]
        body = {
            "tier_id": tier1.id,
            "billing_interval": "month",
            "terms_accepted": True,
        }

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json=body,
        )
        assert res.status_code == 200
        assert fake.checkout_calls[0]["one_time_amount_cents"] == 0
        assert "catchup_cents" not in fake.checkout_calls[0]["metadata"]

        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=1),
            end_at=now + timedelta(days=20),
        )
        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json=body,
        )
        assert res.status_code == 200
        assert fake.checkout_calls[1]["one_time_amount_cents"] == 0

    async def test_re_subscribe_is_not_charged_the_catchup_again(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        # Subscribed once, canceled, coming back: the old free-use window was
        # already settled, so a fresh Checkout collects the plan price only.
        carrier = await _make_carrier(db, usdot="8881224")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=200),
            end_at=now - timedelta(days=170),
        )
        sub = await subscription_service.get_or_create_subscription(db, test_user.id)
        sub.started_at = now - timedelta(days=160)
        sub.status = SubscriptionStatus.canceled
        await sub.save(db)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)
        tiers = await subscription_service.get_or_seed_tiers(db)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tiers[0].id,
                "billing_interval": "month",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200
        assert fake.checkout_calls[0]["one_time_amount_cents"] == 0

    async def test_activation_leaves_the_stripe_cycle_alone(
        self, db: AsyncSession, test_user, monkeypatch
    ):
        # The webhook must not move the billing anchor of the subscription
        # Checkout just created — that is what raised the $0 invoice and the
        # "unused time" credit.  Only the live period is mirrored locally.
        carrier = await _make_carrier(db, usdot="8881223")
        await give_carrier_access(db, test_user, carrier)
        now = datetime.now(UTC)
        await subscription_service.set_free_use(
            db,
            test_user.id,
            start_at=now - timedelta(days=40),
            end_at=now - timedelta(days=10),
        )
        period_start = int(now.timestamp())
        period_end = int((now + timedelta(days=31)).timestamp())

        class _PeriodStripe:
            configured = True

            def get_subscription(self, subscription_id):
                # Current API versions carry the period on the item only.
                return {
                    "items": {
                        "data": [
                            {
                                "current_period_start": period_start,
                                "current_period_end": period_end,
                            }
                        ]
                    }
                }

        monkeypatch.setattr(
            subscription_webhook, "get_stripe_service", lambda: _PeriodStripe()
        )
        # A Stripe stub with no anchor/modify methods at all: any attempt to
        # reshape the cycle would blow up here.
        monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: _PeriodStripe())

        event = {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "mode": "subscription",
                    "subscription": "sub_natural",
                    "metadata": {
                        "user_id": str(test_user.id),
                        "custom": "1",
                        "billing_interval": "month",
                    },
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        sub = await subscription_service.get_subscription(db, test_user.id)
        assert str(sub.status) == "active"
        # Stripe's own period, kept as-is (SQLite drops tzinfo on the round-trip).
        assert int(sub.current_period_end.replace(tzinfo=UTC).timestamp()) == period_end

    async def test_subscription_updated_reads_the_period_off_the_item(
        self, db: AsyncSession, test_user
    ):
        # A subscription.updated payload has no top-level period on current API
        # versions — the renew date must come from the item, never be wiped.
        now = datetime.now(UTC)
        sub = await subscription_service.get_or_create_subscription(db, test_user.id)
        sub.stripe_subscription_id = "sub_items_period"
        sub.status = SubscriptionStatus.active
        sub.current_period_end = now + timedelta(days=5)
        await sub.save(db)
        period_end = int((now + timedelta(days=30)).timestamp())

        event = {
            "type": "customer.subscription.updated",
            "data": {
                "object": {
                    "id": "sub_items_period",
                    "status": "active",
                    "items": {
                        "data": [
                            {
                                "current_period_start": int(now.timestamp()),
                                "current_period_end": period_end,
                                "price": {"id": "price_unknown"},
                            }
                        ]
                    },
                }
            },
        }
        await subscription_webhook.process_stripe_event(db, event)

        sub = await subscription_service.get_subscription(db, test_user.id)
        assert int(sub.current_period_end.replace(tzinfo=UTC).timestamp()) == period_end


class TestSubscriptionChaseSweep:
    """The daily "you're using the platform unpaid" sweep, api side."""

    async def test_chases_unsubscribed_owner_and_delegate(
        self, db: AsyncSession, test_user
    ):
        carrier = await _make_carrier(db, usdot="8881210")
        carrier.owner_id = test_user.id
        await carrier.save(db)
        await _assign_carrier_role(db, test_user, carrier.id, "carrier_owner")
        delegate = await _make_user(db, "chase_delegate@example.com")
        await _assign_carrier_role(db, delegate, carrier.id, "carrier_admin")
        await _assign_carrier_role(db, delegate, carrier.id, "billing_manager")

        notified = await subscription_service.evaluate_subscription_chase(db)
        assert notified == 1

        rows = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.type == NotificationType.subscription_required,
                    UserNotification.client_id == carrier.id,
                )
            )
        ).all()
        # Billing-category fan-out: the owner plus the Admin + Billing Manager.
        assert {r.user_id for r in rows} == {test_user.id, delegate.id}

    async def test_subscribed_owner_is_not_chased(self, db: AsyncSession, test_user):
        carrier = await _make_carrier(db, usdot="8881211")
        carrier.owner_id = test_user.id
        await carrier.save(db)
        sub = await subscription_service.get_or_create_subscription(db, test_user.id)
        sub.status = SubscriptionStatus.active
        await sub.save(db)

        assert await subscription_service.evaluate_subscription_chase(db) == 0

    async def test_task_skips_when_subscription_disabled(self, monkeypatch):
        from src.workers.tasks import subscription_chase

        monkeypatch.setattr(
            subscription_chase,
            "get_async_db",
            None,  # must not be reached when the flag is off
            raising=False,
        )
        settings = SimpleNamespace(SUBSCRIPTION_ENABLED=False)
        monkeypatch.setattr("src.settings.get_settings", lambda: settings)

        result = await subscription_chase._async_scan()
        assert result == {"notified_count": 0, "skipped": True}


class TestClientMinBalance:
    """Per-client prepaid-balance floor (negotiated credit limit)."""

    _BASE = {
        "discount_cents": 0,
        "custom_price_cents": None,
        "custom_annual_price_cents": None,
        "free_use_start_at": None,
        "free_use_end_at": None,
    }

    async def test_config_round_trips_the_floor(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881310")
        await give_carrier_access(db, test_user, carrier)
        headers = {"Authorization": f"Bearer {super_admin_token}"}

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers=headers,
            json={**self._BASE, "min_balance_cents": -50_000},
        )
        assert res.status_code == 200
        assert res.json()["min_balance_cents"] == -50_000

        res = await client.get(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers=headers,
        )
        assert res.status_code == 200
        assert res.json()["min_balance_cents"] == -50_000

    async def test_positive_floor_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={**self._BASE, "min_balance_cents": 5_000},
        )
        assert res.status_code == 422

    async def test_only_a_super_admin_can_set_the_floor(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
        admin_token: str,
    ):
        """The floor is the credit a client is trusted with — nobody self-serves it."""
        body = {**self._BASE, "min_balance_cents": -100_000}
        for token in (test_token, admin_token):
            res = await client.put(
                f"/api/v1/admin/subscription/clients/{test_user.id}/config",
                headers={"Authorization": f"Bearer {token}"},
                json=body,
            )
            assert res.status_code == 403
        assert (
            await subscription_service.get_min_balance_cents(db, test_user.id) is None
        )

    async def test_setting_a_floor_reevaluates_delinquency(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        from fleetmule_core.services.billing import balance_service, delinquency_service

        carrier = await _make_carrier(db, usdot="8881311")
        await give_carrier_access(db, test_user, carrier)
        account = await balance_service.get_or_create_account(db, test_user)
        account.balance_cents = -50_000  # Suspended under the default global flow
        await account.save(db)
        await delinquency_service.evaluate_account(db, account)
        assert (await delinquency_service.evaluate_own_status(db, test_user))[
            "blocks_charges"
        ]

        res = await client.put(
            f"/api/v1/admin/subscription/clients/{test_user.id}/config",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={**self._BASE, "min_balance_cents": -100_000},
        )
        assert res.status_code == 200

        status = await delinquency_service.evaluate_own_status(db, test_user)
        assert status["blocks_charges"] is False

    async def test_client_list_row_carries_the_floor(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881312")
        carrier.owner_id = test_user.id
        await carrier.save(db)
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_min_balance(
            db, test_user.id, min_balance_cents=-25_000
        )

        res = await client.get(
            "/api/v1/admin/subscription/clients",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        row = next(
            item for item in res.json()["items"] if item["user_id"] == test_user.id
        )
        assert row["min_balance_cents"] == -25_000


class TestQuarterlyBilling:
    """The 3-month cadence: pricing, Stripe wiring, and which periods are offered."""

    async def test_checkout_custom_price_quarterly(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8881400")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000, quarterly_cents=255_000
        )
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "custom": True,
                "billing_interval": "quarter",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200
        # The whole 3-month amount is charged once per period, not per month.
        assert fake.ensure_price_calls == [
            {
                "tier_name": "Custom plan",
                "unit_amount_cents": 255_000,
                "interval": "quarter",
            }
        ]
        assert fake.checkout_calls[0]["metadata"]["billing_interval"] == "quarter"
        # Memoized on its own column — never on the monthly/annual one.
        row = await subscription_service.get_custom_price(db, test_user.id)
        assert row.custom_quarterly_stripe_price_id == "price_fake_quarter"
        assert row.custom_stripe_price_id is None

    async def test_checkout_quarterly_blocked_when_only_monthly_is_set(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8881401")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        await subscription_service.set_custom_price(
            db, test_user.id, monthly_cents=90_000
        )
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "custom": True,
                "billing_interval": "quarter",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 409

    async def test_checkout_tier_quarterly_uses_the_quarterly_price(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        carrier = await _make_carrier(db, usdot="8881402")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]  # $750/mo, seeded at $2,025/qtr (10% off)
        # A flat $50/mo discount covers the whole 3-month period.
        await subscription_service.set_discount(db, test_user.id, discount_cents=5_000)
        fake = _FakeStripe()
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: fake)

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "quarter",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 200
        assert fake.ensure_price_calls[0]["unit_amount_cents"] == 202_500
        assert fake.ensure_price_calls[0]["interval"] == "quarter"
        assert fake.ensure_coupon_calls == [{"amount_off_cents": 15_000}]

        await db.refresh(tier1)
        assert tier1.quarterly_stripe_price_id == "price_fake_quarter"
        assert tier1.stripe_price_id is None

    async def test_checkout_rejected_when_the_tier_has_no_quarterly_price(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token, monkeypatch
    ):
        # 0 means "not sold on that cadence" — which is how every tier that
        # predates the quarterly column reads until a super-admin prices it.
        carrier = await _make_carrier(db, usdot="8881403")
        await give_carrier_access(db, test_user, carrier)
        await _seed_account(db, test_user.id)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]
        tier1.quarterly_price_cents = 0
        await tier1.save(db)
        monkeypatch.setattr(sub_ep, "get_stripe_service", lambda: _FakeStripe())

        res = await client.post(
            "/api/v1/users/me/billing/subscription/checkout",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "tier_id": tier1.id,
                "billing_interval": "quarter",
                "terms_accepted": True,
            },
        )
        assert res.status_code == 409
        assert "Quarterly" in res.json()["detail"]

    async def test_quarterly_subscription_prices_at_the_quarterly_rate(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        carrier = await _make_carrier(db, usdot="8881404")
        await give_carrier_access(db, test_user, carrier)
        tiers = await subscription_service.get_or_seed_tiers(db)
        tier1 = tiers[0]  # $750/mo → $2,025/qtr (10% off)
        await subscription_service.set_discount(db, test_user.id, discount_cents=5_000)
        sub = CarrierSubscription(
            user_id=test_user.id,
            tier_id=tier1.id,
            billing_interval="quarter",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_quarter",
        )
        await sub.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["billing_interval"] == "quarter"
        assert body["base_price_cents"] == 202_500
        # $50/mo discount → $150 off the 3-month price.
        assert body["effective_price_cents"] == 187_500

    async def test_available_intervals_follow_what_is_priced(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        # Tiers sold monthly only, and a client whose negotiated price exists on
        # quarterly alone: the picker offers exactly monthly + quarterly.
        carrier = await _make_carrier(db, usdot="8881405")
        await give_carrier_access(db, test_user, carrier)
        for tier in await subscription_service.get_or_seed_tiers(db):
            tier.quarterly_price_cents = 0
            tier.annual_price_cents = 0
            await tier.save(db)
        await subscription_service.set_custom_price(
            db, test_user.id, quarterly_cents=255_000
        )

        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["available_intervals"] == ["month", "quarter"]
        assert body["custom_quarterly_price_cents"] == 255_000
        assert body["custom_price_cents"] is None
        assert body["custom_annual_price_cents"] is None

    async def test_available_intervals_drop_a_cadence_no_tier_is_priced_on(
        self, client: AsyncClient, db: AsyncSession, test_user, test_token: str
    ):
        # No custom price at all, and nothing priced quarterly — the cadence is
        # not offered rather than showing free plans.
        carrier = await _make_carrier(db, usdot="8881406")
        await give_carrier_access(db, test_user, carrier)
        for tier in await subscription_service.get_or_seed_tiers(db):
            tier.quarterly_price_cents = 0
            await tier.save(db)

        res = await client.get(
            "/api/v1/users/me/billing/subscription",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert res.status_code == 200
        assert res.json()["available_intervals"] == ["month", "year"]

    async def test_admin_list_normalizes_quarterly_mrr_to_a_month(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        super_admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="8881407")
        carrier.owner_id = test_user.id
        await carrier.save(db)
        await give_carrier_access(db, test_user, carrier)
        await subscription_service.set_custom_price(
            db, test_user.id, quarterly_cents=270_000
        )
        sub = CarrierSubscription(
            user_id=test_user.id,
            is_custom_price=True,
            billing_interval="quarter",
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_quarter_mrr",
        )
        await sub.save(db)

        res = await client.get(
            "/api/v1/admin/subscription/clients",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert res.status_code == 200
        row = next(
            item for item in res.json()["items"] if item["user_id"] == test_user.id
        )
        assert row["current_mrr_cents"] == 90_000
        assert row["custom_quarterly_price_cents"] == 270_000
        assert row["has_custom_price"] is True
