"""Carrier-owner monthly platform subscription + owner usage analytics.

Mounted globally at ``/api/v1/users/me/billing`` (not nested under a carrier):
the subscription belongs to the carrier-owner *user*.  Every route is gated by
:func:`require_billing_manager` (the owner, or a member holding both the Admin
and Billing Manager roles, acting on the owner's account).

Subscription payment is collected via Stripe **hosted Checkout** (recurring,
card + US bank); the card/bank on file is updated via a **setup-mode Checkout**
(``/subscription/update-payment-method``). Recurring charges and scheduled tier
upgrades are reconciled by the Stripe webhook (see ``webhooks.py``).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.integrations.stripe import (
    SubscriptionNotOnCustomer,
    get_stripe_service,
)
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    ClientDiscount,
    SubscriptionInterval,
    SubscriptionPayment,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service, subscription_service
from sqlalchemy import func
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_billing_manager
from src.schemas.subscription import (
    CheckoutCreate,
    CheckoutUrlRead,
    FreeUsePeriod,
    OwnerUsageCarrier,
    OwnerUsageCarrierBreakdown,
    OwnerUsageSummary,
    OwnerUsageTotals,
    ReceiptUrlRead,
    ScheduledChange,
    SubscriptionPaymentRead,
    SubscriptionRead,
    SubscriptionTierRead,
)
from src.services import subscription_billing, subscription_receipt
from src.settings import get_settings

logger = structlog.get_logger()

router = APIRouter()

BillingManagerDep = Annotated[User, Depends(require_billing_manager)]

# Platform subscription terms (linked from the acceptance checkbox).
TERMS_URL = "https://fleetmule.com/terms"

# Which ``SubscriptionTier`` column memoizes the Stripe Price for each cadence.
_TIER_PRICE_ID_FIELD = {
    SubscriptionInterval.month: "stripe_price_id",
    SubscriptionInterval.quarter: "quarterly_stripe_price_id",
    SubscriptionInterval.year: "annual_stripe_price_id",
}

# Cadence wording for the "not available on this plan" 409.
_INTERVAL_LABEL = {
    SubscriptionInterval.month: "Monthly",
    SubscriptionInterval.quarter: "Quarterly",
    SubscriptionInterval.year: "Annual",
}


def _tier_read(tier: SubscriptionTier | None) -> SubscriptionTierRead | None:
    if tier is None:
        return None
    return SubscriptionTierRead(
        id=tier.id,
        position=tier.position,
        name=tier.name,
        max_trucks=tier.max_trucks,
        price_cents=tier.price_cents,
        quarterly_price_cents=tier.quarterly_price_cents,
        annual_price_cents=tier.annual_price_cents,
        is_enterprise=tier.is_enterprise,
        is_active=tier.is_active,
    )


def _available_intervals(
    pricing: ClientDiscount | None, tiers: list[SubscriptionTier]
) -> list[str]:
    """Cadences this owner can actually buy something on, shortest period first.

    The union of the intervals their negotiated custom price covers and the ones
    at least one active standard tier is priced on — the plan picker shows a
    cadence only when *something* on the page can be bought at it.  Monthly is
    kept as a floor so a catalog that is somehow priced at nothing still renders
    a picker rather than an empty control.
    """
    active = [t for t in tiers if t.is_active]
    offered = set(subscription_service.custom_price_intervals(pricing)) | set(
        subscription_service.tier_intervals(active)
    )
    offered.add(SubscriptionInterval.month)
    return [
        str(interval)
        for interval in (
            SubscriptionInterval.month,
            SubscriptionInterval.quarter,
            SubscriptionInterval.year,
        )
        if interval in offered
    ]


def _require_stripe() -> Any:
    svc = get_stripe_service()
    if not svc.configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stripe is not configured",
        )
    return svc


def _frontend_base() -> str:
    return (get_settings().FRONTEND_BASE_URL or "").rstrip("/")


def _catchup_label(lapsed_at: datetime | None) -> str:
    """Checkout line label for the days used after a free period lapsed.

    Names the exact window being billed ("Platform use Aug 5 – Aug 10, 2026") so
    the extra line on the invoice explains itself.
    """
    now = datetime.now(UTC)
    if lapsed_at is None:  # pragma: no cover — never priced without a window
        return "Platform use before subscribing"
    if lapsed_at.tzinfo is None:
        lapsed_at = lapsed_at.replace(tzinfo=UTC)
    return (
        f"Platform use {lapsed_at.strftime('%b %-d')} – "
        f"{now.strftime('%b %-d, %Y')} (before subscribing)"
    )


# ---------------------------------------------------------------------------
# Subscription state
# ---------------------------------------------------------------------------
@router.get("/subscription", response_model=SubscriptionRead)
async def get_subscription(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> SubscriptionRead:
    """Return the owner's subscription, live truck count, price, and any
    scheduled upgrade banner."""
    sub = await subscription_service.get_or_create_subscription(db, owner.id)
    tiers = await subscription_service.get_or_seed_tiers(db)
    tier_by_id = {t.id: t for t in tiers}

    truck_count = await subscription_service.count_owner_trucks(db, owner.id)
    matched = subscription_service.match_tier_for_trucks(tiers, truck_count)
    current = tier_by_id.get(sub.tier_id)
    # The client_discounts row carries both the flat discount and any absolute
    # per-client custom price (both keyed by user id, settable pre-subscribe).
    pricing = await subscription_service.get_custom_price(db, owner.id)
    # Period-aware: a discount outside its effective window shows as 0.
    discount_cents = subscription_service.active_discount_cents(pricing)

    # Re-evaluate the scheduled auto-upgrade on read so the banner + advance
    # notification stay fresh even without the daily sweep. When a change is
    # scheduled/cleared this also updates the Stripe price (proration none) so
    # the new tier bills from the next cycle.
    scheduled: ScheduledChange | None = None
    if sub.status == "active":
        await subscription_billing.evaluate_and_sync(db, sub, tiers=tiers)
    if sub.scheduled_tier_id is not None:
        to_tier = tier_by_id.get(sub.scheduled_tier_id)
        scheduled = ScheduledChange(
            to_tier_id=sub.scheduled_tier_id,
            to_tier_name=to_tier.name if to_tier else None,
            from_tier_name=current.name if current else None,
            effective_at=sub.scheduled_change_at,
        )

    # Pricing.  A custom-priced subscription bills the negotiated absolute amount
    # for its interval (no tier, no discount math).  Otherwise it's anchored to
    # the current tier when subscribed, else the matched tier (what they'd pay if
    # they subscribed now), minus the flat discount, for the owner's interval.
    interval = sub.billing_interval
    if sub.is_custom_price:
        base_price = (
            subscription_service.custom_price_for_interval(pricing, interval) or 0
        )
        effective = base_price
    else:
        price_tier = current or matched
        base_price = subscription_service.list_price_cents(price_tier, interval)
        effective = subscription_service.effective_price_cents(
            price_tier, discount_cents, interval
        )

    account = await balance_service.get_account(db, owner.id)
    has_pm = bool(account and account.default_payment_method_id) or (
        sub.status == "active"
    )

    return SubscriptionRead(
        status=str(sub.status),
        tier=_tier_read(current),
        billing_interval=str(sub.billing_interval),
        current_period_start=sub.current_period_start,
        current_period_end=sub.current_period_end,
        started_at=sub.started_at,
        cancel_at_period_end=sub.cancel_at_period_end,
        truck_count=truck_count,
        matched_tier=_tier_read(matched),
        discount_cents=discount_cents,
        base_price_cents=base_price,
        effective_price_cents=effective,
        custom_price_cents=pricing.custom_price_cents if pricing else None,
        custom_quarterly_price_cents=(
            pricing.custom_quarterly_price_cents if pricing else None
        ),
        custom_annual_price_cents=(
            pricing.custom_annual_price_cents if pricing else None
        ),
        is_custom_price=sub.is_custom_price,
        available_intervals=_available_intervals(pricing, tiers),
        scheduled_change=scheduled,
        free_use=FreeUsePeriod(
            active=subscription_service.free_use_active(pricing),
            start=pricing.free_use_start_at if pricing else None,
            end=pricing.free_use_end_at if pricing else None,
        ),
        terms_url=TERMS_URL,
        has_payment_method=has_pm,
        stripe_configured=get_stripe_service().configured,
    )


@router.get("/subscription/tiers", response_model=list[SubscriptionTierRead])
async def list_tiers(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> list[SubscriptionTierRead]:
    """Return the active tier catalog for the plan picker."""
    tiers = await subscription_service.list_active_tiers(db)
    return [_tier_read(t) for t in tiers]


# Stripe statuses under which a subscription is billing, or will bill again.
_STRIPE_BILLING_STATUSES = ("active", "trialing", "past_due", "paused")
# Left open by a first payment that never completed, or by dunning that ran
# out. Nothing is being collected, but the subscription has not ended either.
_STRIPE_LEFTOVER_STATUSES = ("incomplete", "unpaid")


def _is_live(sub: CarrierSubscription | None) -> bool:
    """Whether *sub* is a Stripe subscription a plan change can modify in place."""
    return bool(
        sub is not None
        and sub.stripe_subscription_id
        and sub.status in (SubscriptionStatus.active, SubscriptionStatus.past_due)
    )


async def _adopt_stripe_subscription(
    db: AsyncSessionDep,
    svc: Any,
    owner_id: int,
    customer_id: str,
    existing: CarrierSubscription | None,
) -> CarrierSubscription | None:
    """Make our row match the subscription Stripe already has for the customer.

    Called when our row is not live. If Stripe holds a billing subscription
    for the customer, the row is pointed at it and marked live, so the caller
    changes that subscription in place. If Stripe holds only leftovers — an
    unpaid subscription, or a first payment that never completed — they are
    cancelled, so the Checkout about to open is the customer's only one.

    Returns the (possibly updated) row. Raises 502 when Stripe cannot be asked:
    opening a Checkout without knowing is how a second subscription gets made.
    """
    try:
        subs = await asyncio.to_thread(svc.list_customer_subscriptions, customer_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("subscription_list_failed", user_id=owner_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not start checkout",
        ) from exc

    billing = [s for s in subs if s.get("status") in _STRIPE_BILLING_STATUSES]
    if not billing:
        for leftover in subs:
            if leftover.get("status") not in _STRIPE_LEFTOVER_STATUSES:
                continue
            try:
                await asyncio.to_thread(
                    lambda sid=leftover["id"]: svc.cancel_subscription(
                        sid, at_period_end=False
                    )
                )
                logger.info(
                    "subscription_leftover_cancelled",
                    user_id=owner_id,
                    stripe_subscription_id=leftover["id"],
                    stripe_status=leftover.get("status"),
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "subscription_leftover_cancel_failed",
                    user_id=owner_id,
                    stripe_subscription_id=leftover.get("id"),
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Could not start checkout",
                ) from exc
        return existing

    if len(billing) > 1:
        # Already duplicated (from before this check existed). Nothing here can
        # decide which one the customer should keep; say so loudly.
        logger.error(
            "subscription_duplicates_on_stripe",
            user_id=owner_id,
            stripe_subscription_ids=[s.get("id") for s in billing],
        )
    linked_id = existing.stripe_subscription_id if existing is not None else None
    current = next((s for s in billing if s.get("id") == linked_id), billing[0])

    sub = existing or await subscription_service.get_or_create_subscription(
        db, owner_id
    )
    sub.stripe_subscription_id = current["id"]
    sub.status = (
        SubscriptionStatus.past_due
        if current.get("status") == "past_due"
        else SubscriptionStatus.active
    )
    if sub.started_at is None:
        sub.started_at = datetime.now(UTC)
    await sub.save(db)
    logger.warning(
        "subscription_adopted_from_stripe",
        user_id=owner_id,
        stripe_subscription_id=current["id"],
        stripe_status=current.get("status"),
    )
    return sub


@router.post("/subscription/checkout", response_model=CheckoutUrlRead)
async def create_checkout(
    payload: CheckoutCreate, owner: BillingManagerDep, db: AsyncSessionDep
) -> CheckoutUrlRead:
    """Create a Stripe hosted Checkout session to subscribe to / change a tier.

    Requires the owner to have accepted the terms.  Enterprise tiers are
    manual/negotiable and cannot be self-served (409 → contact sales).  The
    resulting subscription is reconciled by the Stripe webhook.
    """
    if not payload.terms_accepted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must accept the terms to subscribe.",
        )

    # ``carrier_id`` says which carrier's onboarding started this checkout. It
    # ends up in the Stripe metadata, and the webhook marks that carrier's plan
    # step complete from it — so it has to be a carrier this account pays for,
    # not whatever id the request carried.
    if payload.carrier_id and payload.carrier_id not in (
        await balance_service.list_owned_carrier_ids(db, owner.id)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="That carrier is not on this billing account.",
        )

    interval = payload.billing_interval
    interval_enum = SubscriptionInterval(interval)
    # A flat per-month discount covers the whole period of a longer cadence.
    discount_months = subscription_service.months_per_interval(interval_enum)

    svc = _require_stripe()
    account = await balance_service.get_or_create_account(db, owner)
    if not account.stripe_customer_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not create a Stripe customer",
        )

    coupon_id: str | None = None
    tier: SubscriptionTier | None = None
    # Active (period-aware) per-month discount applied to a standard-tier
    # subscription; recorded as the Stripe-synced amount so the coupon sync
    # doesn't re-fire on the next read.  0 for the custom-price path.
    applied_discount_cents: int = 0

    if payload.custom:
        # --- Custom negotiated price (absolute amount, no tier, no discount) ---
        pricing = await subscription_service.get_custom_price(db, owner.id)
        unit_amount_cents = subscription_service.custom_price_for_interval(
            pricing, interval
        )
        if not unit_amount_cents or unit_amount_cents <= 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No custom price is set for this billing interval.",
            )
        # Per-client Stripe Price, memoized on the client_discounts row (never on
        # a shared tier column).
        price_id = subscription_service.custom_stripe_price_id_for_interval(
            pricing, interval
        )
        if not price_id:
            try:
                price_id = await asyncio.to_thread(
                    svc.ensure_price,
                    tier_name="Custom plan",
                    unit_amount_cents=unit_amount_cents,
                    interval=interval,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "subscription_custom_price_create_failed", user_id=owner.id
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Could not set up the plan price",
                ) from exc
            subscription_service.set_custom_stripe_price_id(
                pricing, interval_enum, price_id
            )
            await pricing.save(db)
    else:
        # --- Standard tier -----------------------------------------------------
        tier = await SubscriptionTier.find(db, payload.tier_id)
        if tier is None or not tier.is_active:
            raise HTTPException(status_code=404, detail="Plan not found")
        if tier.is_enterprise:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Enterprise plans are custom — please contact sales.",
            )
        unit_amount_cents = subscription_service.list_price_cents(tier, interval_enum)
        if unit_amount_cents <= 0:
            # A tier priced at 0 for a cadence is simply not sold on it — which
            # is how every tier reads on quarterly until a super-admin prices it.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"{_INTERVAL_LABEL[interval_enum]} billing isn't available "
                "for this plan.",
            )

        # Ensure a recurring Stripe Price exists for this tier + interval
        # (memoized on the tier's matching per-interval price column).
        price_id = getattr(tier, _TIER_PRICE_ID_FIELD[interval_enum])
        if not price_id:
            try:
                price_id = await asyncio.to_thread(
                    svc.ensure_price,
                    tier_name=tier.name,
                    unit_amount_cents=unit_amount_cents,
                    interval=interval,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("subscription_price_create_failed", tier_id=tier.id)
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Could not set up the plan price",
                ) from exc
            setattr(tier, _TIER_PRICE_ID_FIELD[interval_enum], price_id)
            await tier.save(db)

        # Apply the per-client discount as a Stripe coupon on the subscription.
        # The discount is a flat per-month amount, so a longer cadence gets the
        # whole period off it (× 3 quarterly, × 12 annually).
        # ``get_discount_cents`` is period-aware, so an out-of-window discount
        # resolves to 0 (no coupon).
        discount_cents = await subscription_service.get_discount_cents(db, owner.id)
        applied_discount_cents = discount_cents
        if discount_cents > 0:
            try:
                coupon_id = await asyncio.to_thread(
                    svc.ensure_coupon,
                    amount_off_cents=discount_cents * discount_months,
                )
            except Exception:  # noqa: BLE001
                logger.warning("subscription_coupon_create_failed", user_id=owner.id)

    metadata = {
        "user_id": str(owner.id),
        "billing_interval": interval,
    }
    if payload.custom:
        metadata["custom"] = "1"
    else:
        metadata["tier_id"] = str(tier.id)
    if payload.carrier_id:
        metadata["carrier_id"] = str(payload.carrier_id)

    # --- Plan change on an existing subscription ---------------------------
    # If the owner already has a live Stripe subscription, change the tier/price
    # IN PLACE instead of opening a second Checkout — a fresh Checkout would mint
    # a new subscription and leave the old one active, double-billing the owner.
    # Proration credits the unused portion of the current plan and bills only the
    # difference on the next invoice, so the full price is never re-collected.
    existing = await subscription_service.get_subscription(db, owner.id)
    if not _is_live(existing):
        # Our row says there is nothing to change in place — but it only learns
        # of a subscription when the webhook arrives. Ask Stripe before opening
        # another Checkout: a customer who has already paid (in another tab, or
        # a moment ago) must have that subscription changed, not a second one
        # created beside it.
        existing = await _adopt_stripe_subscription(
            db, svc, owner.id, account.stripe_customer_id, existing
        )
    # A subscription inherited through an ownership transfer is still on the
    # previous owner's Stripe customer (Stripe cannot move one). Changing it in
    # place would bill the previous owner's card for the new owner's choice, so
    # the change is made only on a subscription that is this owner's own; an
    # inherited one is left to end and the new owner checks out below, on their
    # own customer.
    inherited = False
    if _is_live(existing):
        try:
            await asyncio.to_thread(
                lambda: svc.modify_subscription_price(
                    subscription_id=existing.stripe_subscription_id,
                    price_id=price_id,
                    proration_behavior="create_prorations",
                    metadata=metadata,
                    coupon_id=coupon_id,
                    clear_discounts=coupon_id is None,
                    cancel_at_period_end=False,
                    expected_customer_id=account.stripe_customer_id,
                )
            )
        except SubscriptionNotOnCustomer:
            inherited = True
            logger.info(
                "subscription_change_on_inherited_subscription",
                user_id=owner.id,
                stripe_subscription_id=existing.stripe_subscription_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("subscription_change_failed", user_id=owner.id)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Could not change your plan",
            ) from exc

    if inherited:
        # Make sure the Checkout about to open is this customer's only
        # subscription (cancels leftovers; raises 502 if Stripe can't be asked).
        inherited_id = existing.stripe_subscription_id
        existing = await _adopt_stripe_subscription(
            db, svc, owner.id, account.stripe_customer_id, existing
        )
        if existing is not None and existing.stripe_subscription_id != inherited_id:
            # They already have a subscription of their own at Stripe, and the
            # row now points at it. Asking again changes that one in place.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Your own subscription was found and linked to this "
                    "account. Choose the plan again to change it."
                ),
            )

    if _is_live(existing) and not inherited:
        # Reflect the new plan locally right away (the webhook's
        # customer.subscription.updated reconciles too).  A manual change
        # supersedes any pending truck-count auto-upgrade and reactivates a sub
        # that was set to cancel at period end.
        if payload.custom:
            existing.is_custom_price = True
            existing.tier_id = None
        else:
            existing.is_custom_price = False
            existing.tier_id = tier.id
        # The modify call above set (or cleared, when coupon_id is None) the
        # coupon, so keep the sync marker in step with what Stripe now holds.
        existing.discount_synced_cents = (
            None if payload.custom else applied_discount_cents
        )
        existing.billing_interval = interval_enum
        existing.cancel_at_period_end = False
        existing.scheduled_tier_id = None
        existing.scheduled_change_at = None
        existing.scheduled_change_notified_at = None
        existing.terms_accepted_at = datetime.now(UTC)
        existing.terms_url = TERMS_URL
        await existing.save(db)
        logger.info(
            "subscription_changed_in_place",
            user_id=owner.id,
            custom=payload.custom,
            tier_id=None if payload.custom else tier.id,
        )
        return CheckoutUrlRead(url=None, updated=True)

    # --- First-time subscribe: hosted Checkout ----------------------------
    # Platform access isn't cut off when a free-use period lapses, so an owner
    # can keep working for days before they subscribe.  The subscription itself
    # starts (and renews) today — Stripe's natural cycle — and the days already
    # used are collected once, as a separate one-time line on this same session.
    # Priced off the NET amount so a coupon discounts the catch-up at the same
    # rate as the plan (the session-level coupon comes off the combined total).
    #
    # Only ever on the FIRST subscribe (``started_at`` unstamped): someone who
    # subscribed, canceled, and comes back has already paid for that window, and
    # their old free-use dates would otherwise re-bill a whole period.
    first_subscribe = existing is None or existing.started_at is None
    discount_total_cents = applied_discount_cents * discount_months if coupon_id else 0
    net_amount_cents = max(0, unit_amount_cents - discount_total_cents)
    lapsed_at = (
        subscription_service.free_use_until(
            await subscription_service.get_discount(db, owner.id)
        )
        if first_subscribe
        else None
    )
    catchup_cents = subscription_service.lapsed_use_charge_cents(
        lapsed_at,
        unit_amount_cents=net_amount_cents,
        interval=interval_enum,
    )
    if catchup_cents:
        metadata["catchup_cents"] = str(catchup_cents)
        logger.info(
            "subscription_lapsed_use_catchup",
            user_id=owner.id,
            catchup_cents=catchup_cents,
            free_use_ended_at=lapsed_at.isoformat(),
        )

    # One payable session at a time: each open subscription Checkout can be
    # paid on its own, and each payment creates a subscription.
    try:
        await asyncio.to_thread(
            svc.expire_open_checkout_sessions, account.stripe_customer_id
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("subscription_checkout_expire_failed", user_id=owner.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not start checkout",
        ) from exc

    base = _frontend_base()
    if payload.carrier_id:
        # Initiated from the onboarding wizard — return there to finish the step.
        success_url = f"{base}/onboarding/{payload.carrier_id}?checkout=success"
        cancel_url = f"{base}/onboarding/{payload.carrier_id}?checkout=cancel"
    else:
        # `owner` is carried back so a delegated Billing Manager who manages
        # several owners' accounts returns to the one they just paid for,
        # instead of whichever account the settings tab defaults to.
        success_url = f"{base}/settings/billing?checkout=success&owner={owner.id}"
        cancel_url = f"{base}/settings/billing?checkout=cancel&owner={owner.id}"

    try:
        session = await asyncio.to_thread(
            lambda: svc.create_checkout_session(
                customer_id=account.stripe_customer_id,
                price_id=price_id,
                success_url=success_url,
                cancel_url=cancel_url,
                coupon_id=coupon_id,
                metadata=metadata,
                one_time_amount_cents=catchup_cents,
                one_time_label=_catchup_label(lapsed_at),
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("subscription_checkout_failed", user_id=owner.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not start checkout",
        ) from exc

    # Record terms acceptance + chosen interval now (the subscription itself is
    # set live by the webhook on checkout.session.completed, which re-confirms
    # the interval from the session metadata).
    sub = await subscription_service.get_or_create_subscription(db, owner.id)
    sub.terms_accepted_at = datetime.now(UTC)
    sub.terms_url = TERMS_URL
    sub.billing_interval = SubscriptionInterval(interval)
    await sub.save(db)

    return CheckoutUrlRead(url=session["url"])


@router.post("/subscription/update-payment-method", response_model=CheckoutUrlRead)
async def update_payment_method(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> CheckoutUrlRead:
    """Create a hosted Checkout (setup mode) to update the card / bank on file.

    Returns a Stripe-hosted URL where the owner enters a new card or US bank
    account; the webhook then makes it the default payment method for their
    subscription. Replaces the Stripe Customer Portal.
    """
    svc = _require_stripe()
    account = await balance_service.get_or_create_account(db, owner)
    if not account.stripe_customer_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No billing account to manage yet",
        )
    base = _frontend_base()
    try:
        session = await asyncio.to_thread(
            lambda: svc.create_setup_checkout_session(
                customer_id=account.stripe_customer_id,
                success_url=(f"{base}/settings/billing?setup=success&owner={owner.id}"),
                cancel_url=f"{base}/settings/billing?setup=cancel&owner={owner.id}",
                metadata={"user_id": str(owner.id)},
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("subscription_setup_checkout_failed", user_id=owner.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not start payment-method update",
        ) from exc
    return CheckoutUrlRead(url=session["url"])


@router.post("/subscription/cancel", response_model=SubscriptionRead)
async def cancel_subscription(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> SubscriptionRead:
    """Cancel the owner's subscription at the end of the current period."""
    sub = await subscription_service.get_subscription(db, owner.id)
    if sub is None or not sub.stripe_subscription_id:
        raise HTTPException(status_code=404, detail="No active subscription")
    svc = _require_stripe()
    try:
        await asyncio.to_thread(
            lambda: svc.cancel_subscription(
                sub.stripe_subscription_id, at_period_end=True
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("subscription_cancel_failed", user_id=owner.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not cancel the subscription",
        ) from exc
    sub.cancel_at_period_end = True
    await sub.save(db)
    return await get_subscription(owner, db)


@router.get("/subscription/payments", response_model=FleetPage[SubscriptionPaymentRead])
async def list_subscription_payments(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
) -> Any:
    """Paginated subscription payment history for the owner."""
    stmt = select(SubscriptionPayment).where(SubscriptionPayment.user_id == owner.id)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": SubscriptionPayment.created_at,
            "amount_cents": SubscriptionPayment.amount_cents,
        },
        default_column=SubscriptionPayment.created_at,
    )
    return await paginate(
        db,
        stmt,
        transformer=lambda items: [
            SubscriptionPaymentRead(
                id=p.id,
                tier_name=p.tier_name,
                amount_cents=p.amount_cents,
                discount_cents=p.discount_cents,
                status=p.status,
                period_start=p.period_start,
                period_end=p.period_end,
                paid_at=p.paid_at,
                card_brand=p.card_brand,
                card_last4=p.card_last4,
                receipt_number=p.receipt_number,
                has_receipt=bool(p.receipt_s3_key),
                created_at=p.created_at,
            )
            for p in items
        ],
    )


@router.get(
    "/subscription/payments/{payment_id}/receipt", response_model=ReceiptUrlRead
)
async def get_subscription_receipt(
    payment_id: int, owner: BillingManagerDep, db: AsyncSessionDep
) -> ReceiptUrlRead:
    """Presigned download URL for a subscription charge's receipt PDF.

    Mirrors the top-up receipt download: the PDF is built + stored on demand
    (idempotent) if it hasn't been generated yet, then a short-lived presigned
    S3 URL is returned.
    """
    payment = await SubscriptionPayment.find(db, payment_id)
    if payment is None or payment.user_id != owner.id:
        raise HTTPException(status_code=404, detail="Payment not found")
    if payment.status != "paid":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Receipt is only available for successful payments",
        )

    s3_key = await subscription_receipt.ensure_receipt_stored(db, payment)
    if not s3_key:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not generate the receipt. Please try again shortly.",
        )

    url = get_s3_service().get_presigned_download_url(
        object_name=s3_key,
        filename=f"{payment.receipt_number or f'subscription-{payment.id}'}.pdf",
    )
    if not url:
        raise HTTPException(status_code=500, detail="Could not generate download URL")
    return ReceiptUrlRead(url=url)


# ---------------------------------------------------------------------------
# Owner usage analytics (Usage sub-tab)
# ---------------------------------------------------------------------------
def _month_range(month_str: str | None) -> tuple[date, str]:
    """Return (first-of-month date, 'YYYY-MM'); default = current UTC month."""
    if month_str:
        try:
            d = datetime.strptime(month_str, "%Y-%m").date().replace(day=1)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid month format. Use YYYY-MM.",
            ) from exc
    else:
        d = datetime.now(UTC).date().replace(day=1)
    return d, d.strftime("%Y-%m")


@router.get("/usage/carriers", response_model=list[OwnerUsageCarrier])
async def list_usage_carriers(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> list[OwnerUsageCarrier]:
    """List the owner's carriers for the usage carrier dropdown."""
    carrier_ids = await balance_service.list_owned_carrier_ids(db, owner.id)
    if not carrier_ids:
        return []
    rows = (
        await db.exec(
            select(Carrier.id, Carrier.name)
            .where(Carrier.id.in_(carrier_ids))
            .order_by(Carrier.name)
        )
    ).all()
    return [OwnerUsageCarrier(id=r[0], name=r[1]) for r in rows]


@router.get("/usage/summary", response_model=OwnerUsageSummary)
async def get_owner_usage_summary(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    carrier_id: int | None = Query(
        default=None, description="Scope to one owned carrier; omit for all."
    ),
    month: str | None = Query(
        default=None, description="Month YYYY-MM; defaults to current month."
    ),
) -> OwnerUsageSummary:
    """Owner-scoped usage analytics for the current month.

    ``carrier_id`` omitted = an "All carriers" rollup across every carrier the
    owner owns; otherwise scoped to that single carrier (must be owned).  Reuses
    the per-carrier statistics services and sums them.
    """
    from fleetmule_core.models.driver import (  # noqa: PLC0415
        Vehicle,
        VehicleStatus,
        VehicleType,
    )
    from fleetmule_core.services.usage.carrier_statistics_service import (  # noqa: PLC0415
        get_entity_counts,
        get_monthly_statistics,
    )
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        get_monthly_summary,
    )

    month_start, month_label = _month_range(month)

    owned_ids = await balance_service.list_owned_carrier_ids(db, owner.id)
    if carrier_id is not None:
        if carrier_id not in owned_ids:
            raise HTTPException(status_code=404, detail="Carrier not found")
        scope_ids = [carrier_id]
    else:
        scope_ids = owned_ids

    # Names for the breakdown table.
    name_by_id: dict[int, str] = {}
    if scope_ids:
        rows = (
            await db.exec(
                select(Carrier.id, Carrier.name).where(Carrier.id.in_(scope_ids))
            )
        ).all()
        name_by_id = {r[0]: r[1] for r in rows}

    # Active tractor counts per carrier (one grouped query).
    truck_by_carrier: dict[int, int] = {}
    if scope_ids:
        truck_rows = (
            await db.exec(
                select(Vehicle.client_id, func.count(Vehicle.id))
                .where(
                    Vehicle.client_id.in_(scope_ids),
                    Vehicle.type == VehicleType.tractor,
                    Vehicle.status == VehicleStatus.active,
                    Vehicle.archived_at.is_(None),
                )
                .group_by(Vehicle.client_id)
            )
        ).all()
        truck_by_carrier = {r[0]: int(r[1]) for r in truck_rows}

    totals = OwnerUsageTotals()
    per_carrier: list[OwnerUsageCarrierBreakdown] = []

    for cid in scope_ids:
        stats = await get_monthly_statistics(db, cid, month_start)
        entities = await get_entity_counts(db, cid)
        summary = await get_monthly_summary(db, cid, month_start)
        cats = summary.get("categories", {})

        trucks = truck_by_carrier.get(cid, 0)
        drivers = entities["active_drivers"]["count"]
        apps = entities["driver_applications"]["count"]
        mvr = stats["mvr_checks"]["count"]
        psp = stats["psp_checks"]["count"]
        ch = stats["clearinghouse_queries"]["count"]
        agreements = stats["agreements_signed"]["count"]

        per_carrier.append(
            OwnerUsageCarrierBreakdown(
                carrier_id=cid,
                carrier_name=name_by_id.get(cid, f"Carrier {cid}"),
                active_trucks=trucks,
                active_drivers=drivers,
                driver_applications=apps,
                mvr_checks=mvr,
                psp_checks=psp,
                clearinghouse_queries=ch,
                agreements_signed=agreements,
            )
        )

        totals.active_trucks += trucks
        totals.active_drivers += drivers
        totals.driver_applications += apps
        totals.mvr_checks += mvr
        totals.psp_checks += psp
        totals.clearinghouse_queries += ch
        totals.agreements_signed += agreements
        totals.molly_credits += cats.get("molly_agent", {}).get("credits", 0)
        totals.document_ai_credits += cats.get("document_ai", {}).get("credits", 0)

    return OwnerUsageSummary(
        carrier_id=carrier_id,
        carrier_name=name_by_id.get(carrier_id) if carrier_id else None,
        month=month_label,
        totals=totals,
        per_carrier=per_carrier,
    )
