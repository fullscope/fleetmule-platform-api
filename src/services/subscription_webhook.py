"""Stripe subscription webhook orchestration (api-side).

Reconciles Fleetmule subscription state from Stripe events.  This is the
recurring-billing counterpart to ``billing_service.finalize_topup_succeeded``:
every handler is idempotent and best-effort — a Stripe re-delivery must never
double-count a payment or crash the webhook.

Durable primitives live in fleetmule-core's ``subscription_service`` /
``balance_service`` / ``notification_service``; Stripe access goes through
``get_stripe_service()``.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.integrations.stripe import get_stripe_service
from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    CarrierOnboardingState,
    OnboardingStep,
)
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.services import notification_service
from fleetmule_core.services.billing import balance_service, subscription_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()

# Stripe subscription.status → our CIEnum status.
_STATUS_MAP = {
    "active": SubscriptionStatus.active,
    "trialing": SubscriptionStatus.active,
    "past_due": SubscriptionStatus.past_due,
    "unpaid": SubscriptionStatus.unpaid,
    "canceled": SubscriptionStatus.canceled,
    "incomplete": SubscriptionStatus.incomplete,
    "incomplete_expired": SubscriptionStatus.incomplete,
}


def _ts(value: Any) -> datetime | None:
    """Convert a Stripe unix timestamp (seconds) to an aware UTC datetime."""
    if not value:
        return None
    return datetime.fromtimestamp(int(value), tz=UTC)


def _map_status(stripe_status: str | None) -> SubscriptionStatus:
    return _STATUS_MAP.get(stripe_status or "", SubscriptionStatus.incomplete)


async def _primary_carrier_id(db: AsyncSession, user_id: int) -> int | None:
    carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
    return carrier_ids[0] if carrier_ids else None


async def _sub_by_stripe_id(
    db: AsyncSession, stripe_subscription_id: str | None
) -> CarrierSubscription | None:
    if not stripe_subscription_id:
        return None
    return (
        await db.exec(
            select(CarrierSubscription).where(
                CarrierSubscription.stripe_subscription_id == stripe_subscription_id
            )
        )
    ).first()


async def _tier_by_price_id(
    db: AsyncSession, price_id: str | None
) -> SubscriptionTier | None:
    if not price_id:
        return None
    return (
        await db.exec(
            select(SubscriptionTier).where(SubscriptionTier.stripe_price_id == price_id)
        )
    ).first()


async def process_stripe_event(db: AsyncSession, event: Any) -> None:
    """Dispatch a verified Stripe event to the matching handler (best-effort)."""
    event_type = event.get("type") if hasattr(event, "get") else event["type"]
    obj = event["data"]["object"]
    logger.info("stripe_webhook_event", event_type=event_type)

    handlers = {
        "checkout.session.completed": _handle_checkout_completed,
        "invoice.payment_succeeded": _handle_invoice_paid,
        "invoice.payment_failed": _handle_invoice_failed,
        "customer.subscription.updated": _handle_subscription_updated,
        "customer.subscription.deleted": _handle_subscription_deleted,
    }
    handler = handlers.get(event_type)
    if handler is None:
        return
    await handler(db, obj)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
async def _handle_checkout_completed(db: AsyncSession, session: Any) -> None:
    """A hosted Checkout completed — link + activate the owner's subscription."""
    metadata = dict(session.get("metadata") or {})
    user_id = _safe_int(metadata.get("user_id"))
    tier_id = _safe_int(metadata.get("tier_id"))
    carrier_id = _safe_int(metadata.get("carrier_id"))
    stripe_subscription_id = session.get("subscription")
    if user_id is None:
        logger.warning("stripe_checkout_missing_user")
        return

    sub = await subscription_service.get_or_create_subscription(db, user_id)
    sub.stripe_subscription_id = stripe_subscription_id
    if tier_id is not None:
        sub.tier_id = tier_id
    sub.status = SubscriptionStatus.active
    if sub.started_at is None:
        sub.started_at = datetime.now(UTC)
    sub.cancel_at_period_end = False

    # Pull the live billing period off the created subscription.
    if stripe_subscription_id:
        try:
            stripe_sub = await asyncio.to_thread(
                get_stripe_service().get_subscription, stripe_subscription_id
            )
            sub.current_period_start = _ts(stripe_sub.get("current_period_start"))
            sub.current_period_end = _ts(stripe_sub.get("current_period_end"))
        except Exception:  # noqa: BLE001
            logger.warning("stripe_checkout_period_fetch_failed", user_id=user_id)

    await sub.save(db)

    # Mark the onboarding plan step complete when the flow came from onboarding.
    if carrier_id is not None:
        await _complete_onboarding_step(db, carrier_id, OnboardingStep.select_plan)

    logger.info("subscription_activated", user_id=user_id, tier_id=tier_id)


async def _handle_invoice_paid(db: AsyncSession, invoice: Any) -> None:
    """A recurring invoice was paid — record it + advance the period + upgrade."""
    stripe_subscription_id = invoice.get("subscription")
    sub = await _sub_by_stripe_id(db, stripe_subscription_id)
    if sub is None:
        logger.warning("stripe_invoice_no_subscription", invoice_id=invoice.get("id"))
        return

    tier = await SubscriptionTier.find(db, sub.tier_id) if sub.tier_id else None
    period_start, period_end = _invoice_period(invoice)
    amount = int(invoice.get("amount_paid") or invoice.get("total") or 0)
    discount = _invoice_discount(invoice)

    payment = await subscription_service.record_payment(
        db,
        user_id=sub.user_id,
        subscription_id=sub.id,
        tier_id=sub.tier_id,
        tier_name=tier.name if tier else None,
        amount_cents=amount,
        discount_cents=discount,
        status="paid",
        stripe_invoice_id=invoice.get("id"),
        stripe_payment_intent_id=invoice.get("payment_intent"),
        period_start=period_start,
        period_end=period_end,
        paid_at=_ts((invoice.get("status_transitions") or {}).get("paid_at"))
        or datetime.now(UTC),
    )

    # Advance the stored period + activate.
    if period_start:
        sub.current_period_start = period_start
    if period_end:
        sub.current_period_end = period_end
    sub.status = SubscriptionStatus.active
    await sub.save(db)

    # Apply a scheduled auto-upgrade whose effective date has now passed.
    await _apply_due_upgrade(db, sub)

    carrier_id = await _primary_carrier_id(db, sub.user_id)
    if carrier_id is not None:
        try:
            await notification_service.notify_subscription_payment_succeeded(
                client_id=carrier_id,
                tier_name=(tier.name if tier else "platform"),
                amount_cents=amount,
                payment_id=payment.id,
                db=db,
            )
            await db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("subscription_paid_notify_failed", user_id=sub.user_id)


async def _handle_invoice_failed(db: AsyncSession, invoice: Any) -> None:
    """A recurring charge failed — mark past_due, record it, notify."""
    sub = await _sub_by_stripe_id(db, invoice.get("subscription"))
    if sub is None:
        return
    tier = await SubscriptionTier.find(db, sub.tier_id) if sub.tier_id else None
    amount = int(invoice.get("amount_due") or invoice.get("total") or 0)

    payment = await subscription_service.record_payment(
        db,
        user_id=sub.user_id,
        subscription_id=sub.id,
        tier_id=sub.tier_id,
        tier_name=tier.name if tier else None,
        amount_cents=amount,
        status="failed",
        stripe_invoice_id=invoice.get("id"),
        stripe_payment_intent_id=invoice.get("payment_intent"),
    )

    sub.status = SubscriptionStatus.past_due
    await sub.save(db)

    carrier_id = await _primary_carrier_id(db, sub.user_id)
    if carrier_id is not None:
        try:
            await notification_service.notify_subscription_payment_failed(
                client_id=carrier_id,
                tier_name=(tier.name if tier else "platform"),
                amount_cents=amount,
                payment_id=payment.id,
                db=db,
            )
            await db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("subscription_failed_notify_failed", user_id=sub.user_id)


async def _handle_subscription_updated(db: AsyncSession, subscription: Any) -> None:
    """Sync status / period / tier / cancel flag from a subscription update."""
    sub = await _sub_by_stripe_id(db, subscription.get("id"))
    if sub is None:
        return
    sub.status = _map_status(subscription.get("status"))
    sub.current_period_start = _ts(subscription.get("current_period_start"))
    sub.current_period_end = _ts(subscription.get("current_period_end"))
    sub.cancel_at_period_end = bool(subscription.get("cancel_at_period_end"))

    price_id = _subscription_price_id(subscription)
    tier = await _tier_by_price_id(db, price_id)
    if tier is not None:
        sub.tier_id = tier.id
    await sub.save(db)


async def _handle_subscription_deleted(db: AsyncSession, subscription: Any) -> None:
    """A subscription was fully canceled/ended."""
    sub = await _sub_by_stripe_id(db, subscription.get("id"))
    if sub is None:
        return
    sub.status = SubscriptionStatus.canceled
    sub.cancel_at_period_end = False
    await sub.save(db)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _invoice_period(invoice: Any) -> tuple[datetime | None, datetime | None]:
    lines = (invoice.get("lines") or {}).get("data") or []
    if lines:
        period = lines[0].get("period") or {}
        return _ts(period.get("start")), _ts(period.get("end"))
    return _ts(invoice.get("period_start")), _ts(invoice.get("period_end"))


def _invoice_discount(invoice: Any) -> int:
    amounts = invoice.get("total_discount_amounts") or []
    return sum(int(a.get("amount") or 0) for a in amounts)


def _subscription_price_id(subscription: Any) -> str | None:
    items = (subscription.get("items") or {}).get("data") or []
    if items:
        return (items[0].get("price") or {}).get("id")
    return None


async def _apply_due_upgrade(db: AsyncSession, sub: CarrierSubscription) -> None:
    """If a scheduled tier upgrade's effective date has passed, apply it in Stripe.

    Swaps the subscription's price to the scheduled tier (no proration — it takes
    effect from now) and points the local record at the new tier.
    """
    if sub.scheduled_tier_id is None:
        return
    effective = sub.scheduled_change_at
    if effective is not None and datetime.now(UTC) < effective:
        return  # not due yet

    new_tier = await SubscriptionTier.find(db, sub.scheduled_tier_id)
    if new_tier is None:
        sub.scheduled_tier_id = None
        sub.scheduled_change_at = None
        await sub.save(db)
        return

    svc = get_stripe_service()
    try:
        if not new_tier.stripe_price_id:
            price_id = await asyncio.to_thread(
                svc.ensure_price,
                tier_name=new_tier.name,
                unit_amount_cents=new_tier.price_cents,
            )
            new_tier.stripe_price_id = price_id
            await new_tier.save(db)
        if sub.stripe_subscription_id:
            await asyncio.to_thread(
                lambda: svc.modify_subscription_price(
                    subscription_id=sub.stripe_subscription_id,
                    price_id=new_tier.stripe_price_id,
                    proration_behavior="none",
                )
            )
    except Exception:  # noqa: BLE001
        logger.warning("scheduled_upgrade_apply_failed", user_id=sub.user_id)
        return

    sub.tier_id = new_tier.id
    sub.scheduled_tier_id = None
    sub.scheduled_change_at = None
    sub.scheduled_change_notified_at = None
    await sub.save(db)
    logger.info("scheduled_upgrade_applied", user_id=sub.user_id, tier=new_tier.name)


async def _complete_onboarding_step(
    db: AsyncSession, carrier_id: int, step: OnboardingStep
) -> None:
    """Idempotently mark an onboarding step complete for a carrier (best-effort)."""
    try:
        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier_id
                )
            )
        ).first()
        if state is None:
            state = CarrierOnboardingState(
                client_id=carrier_id, completed_steps=[], skipped_steps=[]
            )
        completed = set(state.completed_steps or [])
        completed.add(step.value)
        skipped = set(state.skipped_steps or [])
        skipped.discard(step.value)
        state.completed_steps = list(completed)
        state.skipped_steps = list(skipped)
        state.current_step = next(
            (
                s
                for s in ONBOARDING_STEP_ORDER
                if s not in completed and s not in skipped
            ),
            None,
        )
        if state.current_step is None and state.completed_at is None:
            state.completed_at = datetime.now(UTC)
        await state.save(db)
    except Exception:  # noqa: BLE001
        logger.warning("onboarding_step_complete_failed", carrier_id=carrier_id)
