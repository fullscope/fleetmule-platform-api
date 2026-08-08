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
from datetime import UTC, datetime

import structlog
from fleetmule_core.integrations.stripe import get_stripe_service
from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    CarrierOnboardingState,
    OnboardingStep,
)
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionInterval,
    SubscriptionPayment,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.services.billing import balance_service, subscription_service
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
    # Independently keep the Stripe coupon in step with the client's *active*
    # (period-aware) discount — applies/removes it exactly once as a bounded
    # discount window opens or closes.
    await _sync_stripe_discount(db, sub)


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


async def _sync_stripe_discount(db: AsyncSession, sub: CarrierSubscription) -> None:
    """Bring the Stripe subscription's coupon in line with the active discount.

    Compares the client's *active* per-month discount (period-aware, 0 outside its
    window) with ``sub.discount_synced_cents`` (what's currently on Stripe) and,
    only on a transition, applies a fresh coupon or clears it — then records the
    new synced amount.  Skips custom-price subs (their price is absolute, no
    discount).  Never raises — a Stripe hiccup self-heals on the next evaluation.
    """
    if not sub.stripe_subscription_id or sub.is_custom_price:
        return

    pricing = await subscription_service.get_discount(db, sub.user_id)
    target = subscription_service.active_discount_cents(pricing)
    current = sub.discount_synced_cents or 0
    if target == current:
        return

    is_annual = sub.billing_interval == SubscriptionInterval.year
    svc = get_stripe_service()
    try:
        if target > 0:
            coupon_id = await asyncio.to_thread(
                svc.ensure_coupon,
                amount_off_cents=target * (12 if is_annual else 1),
            )
            await asyncio.to_thread(
                lambda: svc.set_subscription_discount(
                    subscription_id=sub.stripe_subscription_id, coupon_id=coupon_id
                )
            )
        else:
            await asyncio.to_thread(
                lambda: svc.set_subscription_discount(
                    subscription_id=sub.stripe_subscription_id, coupon_id=None
                )
            )
        sub.discount_synced_cents = target
        await sub.save(db)
        logger.info(
            "subscription_stripe_discount_synced",
            user_id=sub.user_id,
            discount_cents=target,
        )
    except Exception:  # noqa: BLE001
        logger.warning("subscription_stripe_discount_sync_failed", user_id=sub.user_id)


async def apply_free_use_billing_anchor(
    db: AsyncSession, sub: CarrierSubscription
) -> datetime | None:
    """Anchor a late subscriber's billing date to the end of their free period.

    We don't block platform access when a free-use period lapses, so an owner can
    keep working for weeks before they subscribe.  Charging them from the day they
    finally pay would hand them that gap for free, so the first Checkout charge is
    left at the full period price and the *billing date* is moved back onto the
    free-period anniversary: free use ends Aug 1, they subscribe Aug 10 → full
    charge Aug 10, next charge Sep 1.

    Returns the applied anchor, or None when there is nothing to anchor to (no
    free-use window, or it hasn't lapsed) — then Stripe's natural "same day next
    period" cycle stands.  Best-effort: a Stripe failure leaves the subscription
    on its natural cycle rather than failing the activation.
    """
    if not sub.stripe_subscription_id:
        return None

    pricing = await subscription_service.get_discount(db, sub.user_id)
    anchor = subscription_service.next_billing_anchor(
        subscription_service.free_use_until(pricing),
        interval=sub.billing_interval,
    )
    if anchor is None:
        return None

    svc = get_stripe_service()
    try:
        await asyncio.to_thread(
            lambda: svc.set_billing_cycle_anchor(
                subscription_id=sub.stripe_subscription_id, anchor_at=anchor
            )
        )
    except Exception:  # noqa: BLE001
        logger.warning(
            "subscription_billing_anchor_failed",
            user_id=sub.user_id,
            anchor_at=anchor.isoformat(),
        )
        return None

    # Stripe now bills at the anchor; mirror it so the billing tab shows the
    # right next-charge date before ``customer.subscription.updated`` lands.
    sub.current_period_end = anchor
    await sub.save(db)
    logger.info(
        "subscription_billing_anchor_applied",
        user_id=sub.user_id,
        anchor_at=anchor.isoformat(),
        interval=str(sub.billing_interval),
    )
    return anchor


async def reprice_custom_subscription(
    db: AsyncSession,
    sub: CarrierSubscription,
    *,
    unit_amount_cents: int,
) -> None:
    """Re-price an active custom subscription in place (prorated) to a new amount.

    Mints (or reuses) a per-client Stripe Price for ``unit_amount_cents`` on the
    subscription's billing interval, memoizes it on the client's
    ``client_discounts`` row, then modifies the live Stripe subscription with
    ``proration_behavior="create_prorations"`` — the unused portion of the old
    price is credited and only the difference bills on the next invoice (nothing is
    charged at change time).  Used when a super-admin changes a client's custom
    price while they hold an active custom subscription.  Raises on Stripe failure
    so the caller can surface it (nothing else is mutated on failure).
    """
    if not sub.stripe_subscription_id:
        return
    interval = sub.billing_interval
    interval_str = "year" if interval == SubscriptionInterval.year else "month"

    svc = get_stripe_service()
    row = await subscription_service.get_custom_price(db, sub.user_id)
    price_id = subscription_service.custom_stripe_price_id_for_interval(row, interval)
    if not price_id:
        price_id = await asyncio.to_thread(
            svc.ensure_price,
            tier_name="Custom plan",
            unit_amount_cents=unit_amount_cents,
            interval=interval_str,
        )
        if interval == SubscriptionInterval.year:
            row.custom_annual_stripe_price_id = price_id
        else:
            row.custom_stripe_price_id = price_id
        await row.save(db)

    await asyncio.to_thread(
        lambda: svc.modify_subscription_price(
            subscription_id=sub.stripe_subscription_id,
            price_id=price_id,
            proration_behavior="create_prorations",
            metadata={
                "user_id": str(sub.user_id),
                "billing_interval": interval_str,
                "custom": "1",
            },
            clear_discounts=True,
        )
    )
    sub.discount_synced_cents = None
    await sub.save(db)
    logger.info(
        "custom_subscription_repriced",
        user_id=sub.user_id,
        unit_amount_cents=unit_amount_cents,
        interval=interval_str,
    )


async def _reopen_select_plan_onboarding(db: AsyncSession, user_id: int) -> None:
    """Re-surface the ``select_plan`` onboarding step for the owner's carriers.

    A canceled subscription means the owner no longer holds a plan, so the
    "Subscribe to a plan" onboarding step is re-opened (removed from
    completed/skipped) on every carrier they own.  Their next carrier-page visit
    then chases them to re-subscribe.  Best-effort — never raises.
    """
    step = OnboardingStep.select_plan.value
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if not carrier_ids:
            return
        states = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id.in_(carrier_ids)
                )
            )
        ).all()
        for state in states:
            completed = list(state.completed_steps or [])
            skipped = list(state.skipped_steps or [])
            if step not in completed and step not in skipped:
                continue
            completed = [s for s in completed if s != step]
            skipped = [s for s in skipped if s != step]
            state.completed_steps = completed
            state.skipped_steps = skipped
            # Onboarding is no longer fully done now that a step re-opened.
            state.completed_at = None
            done = set(completed) | set(skipped)
            state.current_step = next(
                (s for s in ONBOARDING_STEP_ORDER if s not in done), None
            )
            await state.save(db)
            logger.info(
                "select_plan_onboarding_reopened",
                user_id=user_id,
                carrier_id=state.client_id,
            )
    except Exception:  # noqa: BLE001
        logger.warning("reopen_select_plan_onboarding_failed", user_id=user_id)


def _unused_refund_cents(payment: SubscriptionPayment | None, now: datetime) -> int:
    """Prorated unused portion (cents) of *payment* remaining after *now*.

    ``amount_cents`` scaled by the fraction of the paid period still in the
    future.  Zero when the period has ended, hasn't started, or is unknown.
    """
    if payment is None or not payment.period_start or not payment.period_end:
        return 0
    start, end = payment.period_start, payment.period_end
    # Stored datetimes are tz-aware UTC; guard just in case.
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=UTC)
    total = (end - start).total_seconds()
    remaining = (end - now).total_seconds()
    if total <= 0 or remaining <= 0:
        return 0
    fraction = min(1.0, remaining / total)
    return max(0, int(round(payment.amount_cents * fraction)))


async def cancel_and_refund(db: AsyncSession, sub: CarrierSubscription) -> dict:
    """Cancel *sub* immediately and refund the unused period to the owner's card.

    Refunds the prorated remaining portion of the most recent paid charge back to
    the card (idempotent on a deterministic key), cancels the Stripe subscription
    so no further invoices are raised, marks the local row canceled, and appends a
    ``"refunded"`` row to payment history.  Returns
    ``{refunded_cents, refund_issued, payment_id}``.

    Refund is attempted *before* cancellation so a refund failure aborts the whole
    operation (nothing is canceled); the idempotency key makes a retry safe.
    """
    svc = get_stripe_service()
    now = datetime.now(UTC)

    # The current period's charge = newest paid payment that has a refundable
    # PaymentIntent.  Its proration gives the amount to return.
    payments = await subscription_service.list_payments(db, user_id=sub.user_id)
    current = next(
        (p for p in payments if p.status == "paid" and p.stripe_payment_intent_id),
        None,
    )
    refund_cents = _unused_refund_cents(current, now)

    refund_id: str | None = None
    if current is not None and refund_cents > 0:
        period_key = int(current.period_end.timestamp()) if current.period_end else 0
        result = await asyncio.to_thread(
            lambda: svc.refund_payment_intent(
                payment_intent_id=current.stripe_payment_intent_id,
                amount_cents=refund_cents,
                idempotency_key=f"subcancel-{sub.id}-{period_key}",
            )
        )
        refund_id = result["id"]

    # Cancel now so no further invoices are raised.
    if sub.stripe_subscription_id:
        await asyncio.to_thread(
            lambda: svc.cancel_subscription(
                sub.stripe_subscription_id, at_period_end=False
            )
        )

    sub.status = SubscriptionStatus.canceled
    sub.cancel_at_period_end = False
    sub.scheduled_tier_id = None
    sub.scheduled_change_at = None
    sub.scheduled_change_notified_at = None
    await sub.save(db)

    # Chase the owner to re-subscribe: re-open the plan step so onboarding
    # resurfaces on their next carrier-page visit.
    await _reopen_select_plan_onboarding(db, sub.user_id)

    # Record the refund in payment history (idempotent by the synthetic invoice
    # id built from the Stripe refund id).
    payment_row: SubscriptionPayment | None = None
    if refund_id is not None and refund_cents > 0:
        tier = await SubscriptionTier.find(db, sub.tier_id) if sub.tier_id else None
        plan_name = (
            "Custom plan" if sub.is_custom_price else (tier.name if tier else None)
        )
        payment_row = await subscription_service.record_payment(
            db,
            user_id=sub.user_id,
            subscription_id=sub.id,
            tier_id=sub.tier_id,
            tier_name=plan_name,
            amount_cents=refund_cents,
            status="refunded",
            stripe_invoice_id=f"refund:{refund_id}",
            stripe_payment_intent_id=current.stripe_payment_intent_id,
            period_start=current.period_start,
            period_end=current.period_end,
            paid_at=now,
        )

    logger.info(
        "subscription_canceled_and_refunded",
        user_id=sub.user_id,
        refunded_cents=refund_cents if refund_id else 0,
        refund_issued=bool(refund_id),
    )
    return {
        "refunded_cents": refund_cents if refund_id else 0,
        "refund_issued": bool(refund_id),
        "payment_id": payment_row.id if payment_row else None,
    }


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
