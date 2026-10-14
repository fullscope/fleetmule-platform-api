"""A custom price reaches Stripe before it is stored (ENG-1148).

The admin config and custom-price routes used to commit the new price and then
call Stripe. When Stripe failed, the route answered 502 but the price stayed
stored, so a retry saw no change, skipped Stripe and answered "saved": the
client kept being billed the old amount while the console showed the new one.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.subscription import CarrierSubscription, SubscriptionStatus
from fleetmule_core.services.billing import subscription_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import admin_subscriptions as admin_sub_ep
from src.services import subscription_billing as sb_billing
from tests.conftest import give_carrier_access


class _Stripe:
    """Stripe double whose subscription update fails ``fail_times`` times."""

    configured = True

    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.ensure_price_calls: list[int] = []
        self.modify_calls: list[dict] = []

    def ensure_price(self, *, tier_name, unit_amount_cents, interval="month"):
        self.ensure_price_calls.append(unit_amount_cents)
        return f"price_{unit_amount_cents}_{interval}"

    def modify_subscription_price(self, **kwargs):
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("stripe is down")
        self.modify_calls.append(kwargs)
        return {"id": kwargs.get("subscription_id")}


async def _custom_client(db: AsyncSession, user, dot: str, *, cents: int | None):
    carrier = Client(
        name="Priced Co", usdot_number=dot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    if cents is not None:
        await subscription_service.set_custom_price(db, user.id, monthly_cents=cents)
    sub = CarrierSubscription(
        user_id=user.id,
        tier_id=None,
        is_custom_price=cents is not None,
        billing_interval="month",
        status=SubscriptionStatus.active,
        stripe_subscription_id=f"sub_{dot}",
    )
    await sub.save(db)
    return sub


def _use(monkeypatch, fake: _Stripe) -> None:
    monkeypatch.setattr(admin_sub_ep, "get_stripe_service", lambda: fake)
    monkeypatch.setattr(sb_billing, "get_stripe_service", lambda: fake)


def _config_body(cents: int) -> dict:
    return {
        "discount_cents": 0,
        "custom_price_cents": cents,
        "custom_annual_price_cents": None,
        "free_use_start_at": None,
        "free_use_end_at": None,
    }


def _custom_price_body(cents: int) -> dict:
    return {
        "custom_price_cents": cents,
        "custom_quarterly_price_cents": None,
        "custom_annual_price_cents": None,
    }


async def _stored_monthly(db: AsyncSession, user_id: int) -> int | None:
    row = await subscription_service.get_discount(db, user_id)
    return row.custom_price_cents if row else None


@pytest.mark.parametrize(
    ("route", "body"),
    [("config", _config_body), ("custom-price", _custom_price_body)],
)
async def test_stripe_failure_stores_nothing_and_a_retry_reaches_stripe(
    client: AsyncClient,
    db: AsyncSession,
    test_user,
    super_admin_token,
    monkeypatch,
    route,
    body,
):
    await _custom_client(db, test_user, f"77{len(route):05d}", cents=90_000)
    fake = _Stripe(fail_times=1)
    _use(monkeypatch, fake)
    url = f"/api/v1/admin/subscription/clients/{test_user.id}/{route}"
    headers = {"Authorization": f"Bearer {super_admin_token}"}

    failed = await client.put(url, headers=headers, json=body(95_000))

    assert failed.status_code == 502, failed.text
    assert await _stored_monthly(db, test_user.id) == 90_000

    retried = await client.put(url, headers=headers, json=body(95_000))

    assert retried.status_code == 200, retried.text
    assert retried.json()["repriced_subscription"] is True
    assert len(fake.modify_calls) == 1
    assert fake.modify_calls[0]["price_id"] == "price_95000_month"
    assert await _stored_monthly(db, test_user.id) == 95_000


async def test_a_new_amount_never_reuses_the_old_amounts_stripe_price(
    client: AsyncClient, db: AsyncSession, test_user, super_admin_token, monkeypatch
):
    await _custom_client(db, test_user, "7700101", cents=90_000)
    row = await subscription_service.get_discount(db, test_user.id)
    subscription_service.set_custom_stripe_price_id(row, "month", "price_old_90000")
    await row.save(db)
    fake = _Stripe()
    _use(monkeypatch, fake)

    response = await client.put(
        f"/api/v1/admin/subscription/clients/{test_user.id}/config",
        headers={"Authorization": f"Bearer {super_admin_token}"},
        json=_config_body(95_000),
    )

    assert response.status_code == 200, response.text
    assert fake.ensure_price_calls == [95_000]
    assert fake.modify_calls[0]["price_id"] == "price_95000_month"


async def test_switching_a_tier_client_with_no_price_row_onto_a_custom_price(
    client: AsyncClient, db: AsyncSession, test_user, super_admin_token, monkeypatch
):
    sub = await _custom_client(db, test_user, "7700102", cents=None)
    tiers = await subscription_service.get_or_seed_tiers(db)
    sub.tier_id = tiers[0].id
    await sub.save(db)
    fake = _Stripe()
    _use(monkeypatch, fake)

    response = await client.put(
        f"/api/v1/admin/subscription/clients/{test_user.id}/config",
        headers={"Authorization": f"Bearer {super_admin_token}"},
        json=_config_body(80_000),
    )

    assert response.status_code == 200, response.text
    assert response.json()["switched_to_custom"] is True
    assert fake.modify_calls[0]["price_id"] == "price_80000_month"
    assert await _stored_monthly(db, test_user.id) == 80_000


@pytest.mark.parametrize(
    ("route", "body"),
    [("config", _config_body), ("custom-price", _custom_price_body)],
)
async def test_the_owner_is_told_once_the_new_price_is_stored_and_memoized(
    client: AsyncClient,
    db: AsyncSession,
    test_user,
    super_admin_token,
    monkeypatch,
    route,
    body,
):
    await _custom_client(db, test_user, f"78{len(route):05d}", cents=90_000)
    fake = _Stripe()
    _use(monkeypatch, fake)
    seen_at_notice: list[tuple[int | None, str | None]] = []

    async def notify(**kwargs):
        row = await subscription_service.get_discount(kwargs["db"], test_user.id)
        seen_at_notice.append(
            (
                row.custom_price_cents,
                subscription_service.custom_stripe_price_id_for_interval(row, "month"),
            )
        )

    monkeypatch.setattr(
        admin_sub_ep.notification_service, "notify_subscription_price_changed", notify
    )

    response = await client.put(
        f"/api/v1/admin/subscription/clients/{test_user.id}/{route}",
        headers={"Authorization": f"Bearer {super_admin_token}"},
        json=body(95_000),
    )

    assert response.status_code == 200, response.text
    assert seen_at_notice == [(95_000, "price_95000_month")]
    row = await subscription_service.get_discount(db, test_user.id)
    await db.refresh(row)
    assert (
        subscription_service.custom_stripe_price_id_for_interval(row, "month")
        == "price_95000_month"
    )
