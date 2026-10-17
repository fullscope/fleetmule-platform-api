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
from fleetmule_core.integrations.stripe import StripeService, get_stripe_service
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

# Which ``SubscriptionTier`` column memoizes the Stripe Price for each cadence.
_TIER_PRICE_ID_FIELD = {
    SubscriptionInterval.month: "stripe_price_id",
    SubscriptionInterval.quarter: "quarterly_stripe_price_id",
    SubscriptionInterval.year: "annual_stripe_price_id",
}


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
    interval_enum = SubscriptionInterval(sub.billing_interval)
    interval = str(interval_enum)
    price_id_field = _TIER_PRICE_ID_FIELD[interval_enum]
    price_id = getattr(tier, price_id_field)
    unit_amount_cents = subscription_service.list_price_cents(tier, interval_enum)
    if unit_amount_cents <= 0:
        # The tier they are being moved to isn't sold on their cadence (e.g. a
        # quarterly subscriber whose new tier has no quarterly price).  Leaving
        # Stripe alone keeps them on the price they are paying rather than
        # silently repricing them to nothing; the tier change still stands
        # locally and a super-admin can price the cadence to complete it.
        logger.warning(
            "subscription_stripe_price_sync_skipped_unpriced_interval",
            user_id=sub.user_id,
            tier=tier.name,
            interval=interval,
        )
        return

    svc = get_stripe_service()
    try:
        if not price_id:
            price_id = await asyncio.to_thread(
                svc.ensure_price,
                tier_name=tier.name,
                unit_amount_cents=unit_amount_cents,
                interval=interval,
            )
            setattr(tier, price_id_field, price_id)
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

    # The discount is a flat per-month amount, so a longer cadence comes off by
    # the whole period (× 3 quarterly, × 12 annually).
    months = subscription_service.months_per_interval(sub.billing_interval)
    svc = get_stripe_service()
    try:
        if target > 0:
            coupon_id = await asyncio.to_thread(
                svc.ensure_coupon,
                amount_off_cents=target * months,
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


async def apply_custom_price(
    db: AsyncSession,
    sub: CarrierSubscription,
    *,
    unit_amount_cents: int,
) -> str | None:
    """Move a live subscription onto the client's custom price, from the next cycle.

    Mints a per-client Stripe Price for ``unit_amount_cents`` on the
    subscription's billing interval (or reuses the one memoized on the client's
    ``client_discounts`` row when that row already holds the amount), then
    modifies the live Stripe subscription with
    ``proration_behavior="none"`` — the period the client has already paid for is
    left completely untouched (no credit, no charge, no adjustment line) and the
    new amount is simply what the next invoice bills.

    Used when a super-admin sets or changes a client's custom price.  It covers
    both entry points:

    * the client is **already on a custom price** — a straight re-price;
    * the client is on a **standard tier** — they are switched onto the custom
      price, which means ``tier_id`` is dropped, any tier coupon is cleared
      (a custom price is absolute, discounts never stack on it) and any pending
      truck-count auto-upgrade is cancelled, since ``is_custom_price`` exempts
      them from tier matching for good.

    Returns the Stripe Price id the subscription now bills on, ``None`` when
    there is no Stripe subscription. The caller memoizes it once the amount is
    stored: ``set_custom_price`` clears the memo whenever the amount changes, so
    memoizing here, before the store, would be undone.

    Raises on Stripe failure so the caller can surface it (nothing else is
    mutated on failure).
    """
    if not sub.stripe_subscription_id:
        return None
    interval = SubscriptionInterval(sub.billing_interval)
    interval_str = str(interval)

    svc = get_stripe_service()
    row = await subscription_service.get_custom_price(db, sub.user_id)
    # The admin routes call this before the new amount is stored, so the row
    # may still hold the old one. Its memoized Price is for that old amount:
    # reuse it only when the stored amount matches.
    stored_matches = (
        subscription_service.custom_price_for_interval(row, interval)
        == unit_amount_cents
    )
    price_id = (
        subscription_service.custom_stripe_price_id_for_interval(row, interval)
        if stored_matches
        else None
    )
    if not price_id:
        price_id = await asyncio.to_thread(
            svc.ensure_price,
            tier_name="Custom plan",
            unit_amount_cents=unit_amount_cents,
            interval=interval_str,
        )

    await asyncio.to_thread(
        lambda: svc.modify_subscription_price(
            subscription_id=sub.stripe_subscription_id,
            price_id=price_id,
            proration_behavior="none",
            metadata={
                "user_id": str(sub.user_id),
                "billing_interval": interval_str,
                "custom": "1",
            },
            clear_discounts=True,
        )
    )
    # The subscription is now billed on an absolute negotiated amount: no tier,
    # no coupon, and exempt from truck-count auto-upgrade (so a pending one is
    # dropped rather than left to fire at the next billing date).
    switched_from_tier_id = None if sub.is_custom_price else sub.tier_id
    sub.is_custom_price = True
    sub.tier_id = None
    sub.scheduled_tier_id = None
    sub.scheduled_change_at = None
    sub.scheduled_change_notified_at = None
    sub.discount_synced_cents = None
    await sub.save(db)
    logger.info(
        "custom_subscription_repriced",
        user_id=sub.user_id,
        unit_amount_cents=unit_amount_cents,
        interval=interval_str,
        switched_from_tier_id=switched_from_tier_id,
    )
    return price_id


async def _reopen_select_plan_onboarding(db: AsyncSession, user_id: int) -> None:
    """Re-surface the ``select_plan`` onboarding step for the owner's carriers.

    A canceled subscription means the owner no longer holds a plan, so the
    "Subscribe to a plan" onboarding step is re-opened (removed from
    completed/skipped) on every carrier they own.  Their next carrier-page visit
    then chases them to re-subscribe.  Best-effort — never raises.

    Leaves the commit to the caller.  The rows are locked in id order before
    they are read, so a step someone records on the onboarding page at the same
    moment is kept (ENG-1033).  Everything runs in a savepoint: a failure undoes
    only the reopen, and the cancellation's session and the subscription it
    holds stay usable.
    """
    step = OnboardingStep.select_plan.value
    try:
        async with db.begin_nested():
            carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
            if not carrier_ids:
                return
            states = (
                await db.exec(
                    select(CarrierOnboardingState)
                    .where(CarrierOnboardingState.client_id.in_(carrier_ids))
                    .order_by(CarrierOnboardingState.id)
                    .with_for_update()
                    .execution_options(populate_existing=True)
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
                db.add(state)
                logger.info(
                    "select_plan_onboarding_reopened",
                    user_id=user_id,
                    carrier_id=state.client_id,
                )
    except Exception:  # noqa: BLE001
        logger.warning("reopen_select_plan_onboarding_failed", user_id=user_id)


class RefundUnavailable(Exception):
    """A refund was asked for and is owed, but the payment to refund is unknown.

    Raised before anything is cancelled, so the caller can say so instead of
    cancelling the subscription and silently refunding nothing.
    """


def _unused_refund_cents(
    payment: SubscriptionPayment | None,
    now: datetime,
    *,
    amount_cents: int | None = None,
) -> int:
    """Prorated unused portion (cents) of *payment* remaining after *now*.

    The amount (``amount_cents``, default the payment's own) scaled by the
    fraction of the paid period still in the future.  Zero when the period has
    ended, hasn't started, or is unknown.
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
    base = payment.amount_cents if amount_cents is None else amount_cents
    return max(0, int(round(base * fraction)))


async def _refund_basis(
    svc: StripeService, payment: SubscriptionPayment
) -> tuple[str | None, int]:
    """``(payment_intent_id, plan_cents)`` for the paid invoice behind *payment*.

    Both come from the invoice as Stripe holds it now:

    * The PaymentIntent.  Invoice webhooks from Stripe API versions since
      2025-03-31 carry no ``payment_intent``, so rows recorded from them have
      none stored, and a refund that looked only at the row found nothing to
      refund.
    * The plan amount.  ``amount_cents`` is everything the invoice collected.
      A first invoice can include the one-off catch-up for use before
      subscribing; that was for days already used and is not part of what the
      unused period is worth.

    Falls back to what the row holds when the invoice cannot be read.
    """
    intent_id = payment.stripe_payment_intent_id
    plan_cents = payment.amount_cents
    invoice_id = payment.stripe_invoice_id
    if not invoice_id or invoice_id.startswith("refund:"):
        return intent_id, plan_cents
    try:
        invoice = await asyncio.to_thread(svc.get_invoice, invoice_id)
    except Exception:  # noqa: BLE001
        logger.warning(
            "subscription_refund_invoice_unreadable",
            payment_id=payment.id,
            invoice_id=invoice_id,
            exc_info=True,
        )
        return intent_id, plan_cents
    intent_id = intent_id or StripeService.invoice_payment_intent_id(invoice)
    one_off = StripeService.invoice_one_off_cents(invoice)
    return intent_id, max(0, plan_cents - one_off)


async def cancel_immediately(
    db: AsyncSession, sub: CarrierSubscription, *, refund: bool
) -> dict:
    """Cancel *sub* now, optionally refunding the unused period to the card.

    With ``refund``, the prorated remaining portion of the most recent paid
    charge goes back to the card (idempotent on a deterministic key) and a
    ``"refunded"`` row is appended to payment history.  Either way the Stripe
    subscription is canceled so no further invoices are raised and the local row
    is marked canceled — without ``refund`` the owner simply loses the rest of
    the period they paid for.  Returns ``{refunded_cents, refund_issued,
    payment_id}``.

    Refund is attempted *before* cancellation so a refund failure aborts the whole
    operation (nothing is canceled); the idempotency key makes a retry safe.

    Raises :class:`RefundUnavailable` — again before anything is canceled —
    when a refund is owed but the payment behind it cannot be identified.
    Having nothing to refund (no paid charge, or the paid period is over) is
    not that: the subscription is canceled and ``refund_issued`` is false.
    """
    svc = get_stripe_service()
    now = datetime.now(UTC)

    # The current period's charge = the newest paid payment.  Its proration
    # gives the amount to return.
    current: SubscriptionPayment | None = None
    refund_cents = 0
    intent_id: str | None = None
    if refund:
        payments = await subscription_service.list_payments(db, user_id=sub.user_id)
        current = next((p for p in payments if p.status == "paid"), None)
        if current is not None and _unused_refund_cents(current, now) > 0:
            intent_id, plan_cents = await _refund_basis(svc, current)
            refund_cents = _unused_refund_cents(current, now, amount_cents=plan_cents)
            if refund_cents > 0 and not intent_id:
                raise RefundUnavailable(
                    f"No PaymentIntent found for subscription payment {current.id}"
                )
            if intent_id and not current.stripe_payment_intent_id:
                # Keep it, so the history row and any later look-up have it.
                current.stripe_payment_intent_id = intent_id
                await current.save(db)

    refund_id: str | None = None
    if current is not None and refund_cents > 0:
        period_key = int(current.period_end.timestamp()) if current.period_end else 0
        result = await asyncio.to_thread(
            lambda: svc.refund_payment_intent(
                payment_intent_id=intent_id,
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
    # Committed here, not by whoever commits next: the reopen holds the
    # carriers' onboarding rows locked until then.
    await db.commit()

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
        "subscription_canceled_immediately",
        user_id=sub.user_id,
        refund_requested=refund,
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
