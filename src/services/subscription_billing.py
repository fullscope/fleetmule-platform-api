"""API-side subscription orchestration — apply scheduled tier changes to Stripe.

Bridges the Stripe-free scheduling in fleetmule-core's ``subscription_service``
to Stripe.  When the core **schedules** an auto-upgrade (truck count grew past
the tier) or **clears** one (truck count dropped back), this updates the Stripe
subscription's price with ``proration_behavior="none"`` so the new tier is billed
from the **next billing cycle** — no mid-cycle charge, exact "from next billing
start date" behaviour.

The invariant maintained is: the Stripe subscription's active price equals the
**effective tier** = ``scheduled_tier_id or tier_id``.  We only call Stripe when
the scheduled state actually transitions (None→X, X→None, X→Y), so a plain
billing-page load never makes a redundant Stripe call.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.integrations.stripe import get_stripe_service
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionInterval,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.services.billing import subscription_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()


async def evaluate_and_sync(
    db: AsyncSession,
    sub: CarrierSubscription,
    *,
    tiers: list[SubscriptionTier] | None = None,
) -> None:
    """Evaluate the scheduled auto-upgrade and, if it changed, sync Stripe's price.

    Runs the core (Stripe-free) evaluation first; if the pending upgrade
    transitioned (newly scheduled, cleared, or re-targeted) the Stripe
    subscription's price is set to the effective tier so it bills from the next
    cycle.
    """
    old_scheduled = sub.scheduled_tier_id
    await subscription_service.evaluate_scheduled_upgrade(db, sub, tiers=tiers)
    if sub.scheduled_tier_id != old_scheduled:
        await _sync_stripe_price(db, sub)


async def _sync_stripe_price(db: AsyncSession, sub: CarrierSubscription) -> None:
    """Set the Stripe subscription price to the effective tier (best-effort).

    Effective tier = ``scheduled_tier_id or tier_id``.  ``proration_behavior=
    "none"`` makes the change take effect at the next renewal with no mid-cycle
    charge.  Never raises — a Stripe hiccup self-heals on the next evaluation.
    """
    if not sub.stripe_subscription_id:
        return
    effective_tier_id = sub.scheduled_tier_id or sub.tier_id
    if effective_tier_id is None:
        return
    tier = await SubscriptionTier.find(db, effective_tier_id)
    if tier is None:
        return

    # Keep the subscriber on their chosen billing interval when swapping tiers.
    is_annual = sub.billing_interval == SubscriptionInterval.year
    interval = "year" if is_annual else "month"
    price_id = tier.annual_stripe_price_id if is_annual else tier.stripe_price_id
    unit_amount_cents = tier.annual_price_cents if is_annual else tier.price_cents

    svc = get_stripe_service()
    try:
        if not price_id:
            price_id = await asyncio.to_thread(
                svc.ensure_price,
                tier_name=tier.name,
                unit_amount_cents=unit_amount_cents,
                interval=interval,
            )
            if is_annual:
                tier.annual_stripe_price_id = price_id
            else:
                tier.stripe_price_id = price_id
            await tier.save(db)
        await asyncio.to_thread(
            lambda: svc.modify_subscription_price(
                subscription_id=sub.stripe_subscription_id,
                price_id=price_id,
                proration_behavior="none",
            )
        )
        logger.info(
            "subscription_stripe_price_synced",
            user_id=sub.user_id,
            effective_tier=tier.name,
            interval=interval,
        )
    except Exception:  # noqa: BLE001
        logger.warning("subscription_stripe_price_sync_failed", user_id=sub.user_id)


async def evaluate_all_and_sync(db: AsyncSession) -> int:
    """Daily-scan variant: evaluate + Stripe-sync every active subscription.

    Returns the number of subscriptions processed.  Each is guarded so one
    failure can't abort the sweep.
    """
    tiers = await subscription_service.get_or_seed_tiers(db)
    subs = (
        await db.exec(
            select(CarrierSubscription).where(
                CarrierSubscription.status == SubscriptionStatus.active
            )
        )
    ).all()
    for sub in subs:
        try:
            await evaluate_and_sync(db, sub, tiers=tiers)
        except Exception:  # noqa: BLE001
            logger.warning("subscription_evaluate_and_sync_failed", user_id=sub.user_id)
    logger.info("subscription_scan_complete", subscription_count=len(subs))
    return len(subs)
