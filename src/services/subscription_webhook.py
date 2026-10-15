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
import json
from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.integrations.stripe import StripeService, get_stripe_service
from fleetmule_core.models.onboarding import (
    ONBOARDING_STEP_ORDER,
    OnboardingStep,
)
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionInterval,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.services import notification_service
from fleetmule_core.services.billing import balance_service, subscription_service
from sqlmodel import or_, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.onboarding_state import get_or_create_state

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


def _to_plain(obj: Any) -> dict:
    """Convert a Stripe SDK object (or dict) to a plain recursive dict.

    Stripe ``StripeObject`` instances don't implement ``.get()`` and have no
    public recursive-dict method, so we round-trip their JSON string form. Plain
    dicts (e.g. from tests or a re-parsed webhook payload) pass through.
    """
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    try:
        return json.loads(str(obj))
    except (TypeError, ValueError):
        return {}


def _ts(value: Any) -> datetime | None:
    """Convert a Stripe unix timestamp (seconds) to an aware UTC datetime."""
    if not value:
        return None
    return datetime.fromtimestamp(int(value), tz=UTC)


# Local statuses under which the row's Stripe subscription is still billing.
_LIVE_STATUSES = (SubscriptionStatus.active, SubscriptionStatus.past_due)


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


async def _resolve_subscription_for_invoice(
    db: AsyncSession, invoice: Any
) -> CarrierSubscription | None:
    """Find the local subscription for an invoice, robust across Stripe versions.

    Two failure modes are handled:

    * **Field move.** Stripe API versions from 2025 on (e.g. ``2026-06-24``)
      dropped the top-level ``invoice.subscription`` field and moved the id under
      ``invoice.parent.subscription_details``.  ``_invoice_subscription_id`` reads
      both shapes.
    * **First-invoice race.** ``invoice.payment_succeeded`` for a brand-new
      subscription can arrive before ``checkout.session.completed`` has linked the
      Stripe subscription id onto the local row, so a lookup by id misses.  The
      webhook returns 200, so Stripe never retries and the *first* payment would
      be lost.  We self-heal by resolving the owner from the subscription
      metadata (``user_id``) and linking the id on the fly.
    """
    stripe_subscription_id = _invoice_subscription_id(invoice)
    sub = await _sub_by_stripe_id(db, stripe_subscription_id)
    if sub is not None:
        return sub

    meta = _invoice_subscription_metadata(invoice)
    user_id = _safe_int(meta.get("user_id"))
    if user_id is None:
        return None

    sub = await subscription_service.get_or_create_subscription(db, user_id)
    changed = False
    if stripe_subscription_id and sub.stripe_subscription_id != stripe_subscription_id:
        if sub.stripe_subscription_id and sub.status in _LIVE_STATUSES:
            # The row is on another live subscription. This invoice belongs to
            # one the app does not track (a duplicate); linking to it would
            # flip the row back and forth between the two with every invoice.
            logger.error(
                "stripe_invoice_for_untracked_subscription",
                user_id=user_id,
                tracked=sub.stripe_subscription_id,
                invoiced=stripe_subscription_id,
            )
            return sub
        sub.stripe_subscription_id = stripe_subscription_id
        changed = True
    tier_id = _safe_int(meta.get("tier_id"))
    if tier_id is not None and sub.tier_id is None:
        sub.tier_id = tier_id
        changed = True
    if meta.get("custom") == "1" and not sub.is_custom_price:
        sub.is_custom_price = True
        changed = True
    if changed:
        await sub.save(db)
        logger.info(
            "stripe_invoice_subscription_linked",
            user_id=user_id,
            stripe_subscription_id=stripe_subscription_id,
        )
    return sub


async def _tier_by_price_id(
    db: AsyncSession, price_id: str | None
) -> SubscriptionTier | None:
    """Find the tier billed at *price_id*, matching any interval's Stripe Price."""
    if not price_id:
        return None
    return (
        await db.exec(
            select(SubscriptionTier).where(
                or_(
                    SubscriptionTier.stripe_price_id == price_id,
                    SubscriptionTier.quarterly_stripe_price_id == price_id,
                    SubscriptionTier.annual_stripe_price_id == price_id,
                )
            )
        )
    ).first()


def _interval_for_price_id(
    tier: SubscriptionTier | None, price_id: str | None
) -> SubscriptionInterval:
    """Which billing interval *price_id* corresponds to on *tier* (default month)."""
    if tier is None or not price_id:
        return SubscriptionInterval.month
    if tier.annual_stripe_price_id == price_id:
        return SubscriptionInterval.year
    if tier.quarterly_stripe_price_id == price_id:
        return SubscriptionInterval.quarter
    return SubscriptionInterval.month


async def _is_client_custom_price_id(
    db: AsyncSession, user_id: int, price_id: str | None
) -> bool:
    """Whether *price_id* is this client's negotiated custom Stripe Price (on any
    interval).  Used to authoritatively label a paid invoice as the custom plan."""
    if not price_id:
        return False
    row = await subscription_service.get_custom_price(db, user_id)
    if row is None:
        return False
    return price_id in (
        row.custom_stripe_price_id,
        row.custom_quarterly_stripe_price_id,
        row.custom_annual_stripe_price_id,
    )


async def process_stripe_event(db: AsyncSession, event: Any) -> None:
    """Dispatch a verified Stripe event to the matching handler (best-effort)."""
    # Normalize the Stripe event (a StripeObject) to a plain recursive dict so
    # all handler `.get()` access works.
    event = _to_plain(event)
    event_type = event.get("type")
    obj = (event.get("data") or {}).get("object") or {}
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
    """A hosted Checkout completed.

    ``mode == "subscription"`` links + activates the owner's subscription;
    ``mode == "setup"`` saves the new card/bank as the default payment method.
    """
    metadata = dict(session.get("metadata") or {})
    user_id = _safe_int(metadata.get("user_id"))
    if user_id is None:
        logger.warning("stripe_checkout_missing_user")
        return

    if session.get("mode") == "setup":
        await _apply_setup_payment_method(db, user_id, session)
        return

    tier_id = _safe_int(metadata.get("tier_id"))
    is_custom = metadata.get("custom") == "1"
    carrier_id = _safe_int(metadata.get("carrier_id"))
    stripe_subscription_id = session.get("subscription")

    sub = await subscription_service.get_or_create_subscription(db, user_id)
    if (
        sub.stripe_subscription_id
        and stripe_subscription_id
        and sub.stripe_subscription_id != stripe_subscription_id
        and sub.status in _LIVE_STATUSES
    ):
        await _retire_superseded_subscription(
            user_id, sub.stripe_subscription_id, stripe_subscription_id
        )
    sub.stripe_subscription_id = stripe_subscription_id
    if is_custom:
        # Negotiated custom price — no tier, exempt from truck-count upgrade.
        sub.is_custom_price = True
        sub.tier_id = None
    elif tier_id is not None:
        sub.is_custom_price = False
        sub.tier_id = tier_id
    interval = metadata.get("billing_interval")
    if interval in ("month", "quarter", "year"):
        sub.billing_interval = SubscriptionInterval(interval)
    sub.status = SubscriptionStatus.active
    if sub.started_at is None:
        sub.started_at = datetime.now(UTC)
    sub.cancel_at_period_end = False
    # The Checkout session applied the client's active discount as a coupon, so
    # record it as the synced amount — otherwise the next evaluate_and_sync read
    # would redundantly re-apply an identical coupon.  Custom subs carry no
    # discount (their price is absolute).
    sub.discount_synced_cents = (
        None
        if is_custom
        else await subscription_service.get_discount_cents(db, user_id)
    )

    # Pull the live billing period off the created subscription.
    if stripe_subscription_id:
        try:
            stripe_sub = _to_plain(
                await asyncio.to_thread(
                    get_stripe_service().get_subscription, stripe_subscription_id
                )
            )
            period_start, period_end = _subscription_period(stripe_sub)
            if period_start:
                sub.current_period_start = period_start
            if period_end:
                sub.current_period_end = period_end
        except Exception:  # noqa: BLE001
            logger.warning("stripe_checkout_period_fetch_failed", user_id=user_id)

    await sub.save(db)

    # Mark the onboarding plan step complete when the flow came from onboarding.
    if carrier_id is not None:
        await _complete_onboarding_step(db, carrier_id, OnboardingStep.select_plan)

    logger.info("subscription_activated", user_id=user_id, tier_id=tier_id)


async def _retire_superseded_subscription(
    user_id: int, old_subscription_id: str, new_subscription_id: str
) -> None:
    """Stop the subscription a newly completed Checkout has replaced.

    The row is about to point at the new subscription; the old one would keep
    billing in Stripe with nothing in the app able to show, change or cancel it.
    It is set to end at its period end (no further charges) rather than cut off,
    since the customer has paid for that period. Logged as an error because the
    customer has now paid for two overlapping periods and someone should decide
    about the difference. Best-effort: never blocks the activation.
    """
    svc = get_stripe_service()
    try:
        old = _to_plain(
            await asyncio.to_thread(svc.get_subscription, old_subscription_id)
        )
        if old.get("status") not in ("active", "trialing", "past_due", "paused"):
            return
        if old.get("cancel_at_period_end"):
            # Already ending: a subscription inherited through an ownership
            # transfer, which the new owner has now replaced with their own.
            # That is the expected way out, not a duplicate to chase.
            return
        await asyncio.to_thread(
            lambda: svc.cancel_subscription(old_subscription_id, at_period_end=True)
        )
        logger.error(
            "subscription_superseded",
            user_id=user_id,
            retired=old_subscription_id,
            kept=new_subscription_id,
        )
    except Exception:  # noqa: BLE001
        logger.exception(
            "subscription_supersede_failed",
            user_id=user_id,
            retired=old_subscription_id,
            kept=new_subscription_id,
        )


async def _apply_setup_payment_method(
    db: AsyncSession, user_id: int, session: Any
) -> None:
    """A setup-mode Checkout completed — make the new card/bank the default.

    Reads the SetupIntent's payment method, sets it as the default on the Stripe
    customer, then mirrors it locally for display.

    Pointing the *subscription* at the new payment method is a separate,
    best-effort leg: a subscription inherited through a carrier ownership
    transfer still lives on the previous owner's Stripe customer (Stripe cannot
    move a subscription between customers), and Stripe rejects a default payment
    method belonging to anyone else.  That must not lose the card the owner just
    entered — their customer default is saved either way, so top-ups and any
    subscription they start themselves use it.
    """
    account = await balance_service.get_account(db, user_id)
    if account is None or not account.stripe_customer_id:
        return
    setup_intent_id = session.get("setup_intent")
    if not setup_intent_id:
        return

    svc = get_stripe_service()
    try:
        si = _to_plain(
            await asyncio.to_thread(svc.retrieve_setup_intent, setup_intent_id)
        )
        payment_method_id = si.get("payment_method")
        if not payment_method_id:
            return
        await asyncio.to_thread(
            lambda: svc.set_default_payment_method(
                customer_id=account.stripe_customer_id,
                payment_method_id=payment_method_id,
            )
        )
    except Exception:  # noqa: BLE001
        logger.warning("setup_payment_method_apply_failed", user_id=user_id)
        return

    account.default_payment_method_id = payment_method_id
    await account.save(db)
    logger.info("subscription_payment_method_updated", user_id=user_id)

    sub = await subscription_service.get_subscription(db, user_id)
    if sub is not None and sub.stripe_subscription_id:
        try:
            await asyncio.to_thread(
                lambda: svc.set_default_payment_method(
                    customer_id=account.stripe_customer_id,
                    payment_method_id=payment_method_id,
                    subscription_id=sub.stripe_subscription_id,
                )
            )
        except Exception:  # noqa: BLE001
            # The subscription keeps charging whatever it charged before — for a
            # transferred carrier that is the previous owner's card.
            logger.warning(
                "subscription_default_payment_method_unchanged",
                user_id=user_id,
                stripe_subscription_id=sub.stripe_subscription_id,
            )


async def _handle_invoice_paid(db: AsyncSession, invoice: Any) -> None:
    """A recurring invoice was paid — record it + advance the period + upgrade."""
    sub = await _resolve_subscription_for_invoice(db, invoice)
    if sub is None:
        logger.warning("stripe_invoice_no_subscription", invoice_id=invoice.get("id"))
        return

    # The invoice's billed price is authoritative for whether this charge was a
    # standard tier or the client's custom price.  A plan switch (custom → tier or
    # tier → custom) can leave the stored ``is_custom_price`` flag momentarily
    # stale — e.g. ``invoice.payment_succeeded`` arriving before
    # ``checkout.session.completed`` — so reconcile the flag from the billed price.
    billed_price_id = _invoice_price_id(invoice)
    billed_tier = await _tier_by_price_id(db, billed_price_id)
    if billed_tier is not None:
        if sub.is_custom_price:
            sub.is_custom_price = False
            sub.tier_id = billed_tier.id
    elif await _is_client_custom_price_id(db, sub.user_id, billed_price_id):
        if not sub.is_custom_price:
            sub.is_custom_price = True
            sub.tier_id = None

    tier = await SubscriptionTier.find(db, sub.tier_id) if sub.tier_id else None
    plan_name = "Custom plan" if sub.is_custom_price else (tier.name if tier else None)
    period_start, period_end = _invoice_period(invoice)
    amount = int(invoice.get("amount_paid") or invoice.get("total") or 0)
    discount = _invoice_discount(invoice)

    payment = await subscription_service.record_payment(
        db,
        user_id=sub.user_id,
        subscription_id=sub.id,
        tier_id=sub.tier_id,
        tier_name=plan_name,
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

    # Move the stored tier to whatever the invoice actually billed. The
    # scheduled upgrade's price was already pushed to Stripe when it was
    # scheduled (subscription_billing._sync_stripe_price), so the renewal invoice
    # already reflects the new tier — here we just advance tier_id + clear a
    # consumed upgrade.  Custom-priced subs have no tier, so skip reconciliation.
    if not sub.is_custom_price:
        await _reconcile_tier_from_invoice(db, sub, invoice)

    carrier_id = await _primary_carrier_id(db, sub.user_id)
    if carrier_id is not None:
        try:
            await notification_service.notify_subscription_payment_succeeded(
                client_id=carrier_id,
                tier_name=(plan_name or "platform"),
                amount_cents=amount,
                payment_id=payment.id,
                db=db,
            )
            await db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("subscription_paid_notify_failed", user_id=sub.user_id)


async def _handle_invoice_failed(db: AsyncSession, invoice: Any) -> None:
    """A recurring charge failed — mark past_due, record it, notify."""
    sub = await _resolve_subscription_for_invoice(db, invoice)
    if sub is None:
        return
    tier = await SubscriptionTier.find(db, sub.tier_id) if sub.tier_id else None
    plan_name = "Custom plan" if sub.is_custom_price else (tier.name if tier else None)
    amount = int(invoice.get("amount_due") or invoice.get("total") or 0)

    payment = await subscription_service.record_payment(
        db,
        user_id=sub.user_id,
        subscription_id=sub.id,
        tier_id=sub.tier_id,
        tier_name=plan_name,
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
                tier_name=(plan_name or "platform"),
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
    period_start, period_end = _subscription_period(subscription)
    if period_start:
        sub.current_period_start = period_start
    if period_end:
        sub.current_period_end = period_end
    sub.cancel_at_period_end = bool(subscription.get("cancel_at_period_end"))

    price_id = _subscription_price_id(subscription)
    tier = await _tier_by_price_id(db, price_id)
    if tier is not None:
        sub.tier_id = tier.id
        sub.billing_interval = _interval_for_price_id(tier, price_id)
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


def _invoice_subscription_id(invoice: Any) -> str | None:
    """Return the Stripe subscription id for an invoice, across API versions.

    Legacy invoices expose ``invoice.subscription``.  Stripe API versions from
    2025 on removed that field and nest the id under
    ``invoice.parent.subscription_details.subscription``.
    """
    sub = invoice.get("subscription")
    if isinstance(sub, dict):
        sub = sub.get("id")
    if sub:
        return sub
    details = (invoice.get("parent") or {}).get("subscription_details") or {}
    sub = details.get("subscription")
    if isinstance(sub, dict):
        sub = sub.get("id")
    return sub


def _invoice_subscription_metadata(invoice: Any) -> dict:
    """Subscription metadata mirrored onto the invoice (newer API versions).

    ``invoice.parent.subscription_details.metadata`` reflects the subscription's
    metadata at invoice creation — for us ``{user_id, tier_id, carrier_id}``.
    """
    details = (invoice.get("parent") or {}).get("subscription_details") or {}
    return dict(details.get("metadata") or {})


def _invoice_period(invoice: Any) -> tuple[datetime | None, datetime | None]:
    """The billing period an invoice paid for: its plan line's period.

    An invoice can carry other lines (the one-off catch-up on a first invoice,
    prorations after a plan change), and the plan line is not always first.
    """
    line = StripeService.invoice_plan_line(invoice)
    if line is not None:
        period = line.get("period") or {}
        return _ts(period.get("start")), _ts(period.get("end"))
    return _ts(invoice.get("period_start")), _ts(invoice.get("period_end"))


def _invoice_discount(invoice: Any) -> int:
    amounts = invoice.get("total_discount_amounts") or []
    return sum(int(a.get("amount") or 0) for a in amounts)


def _invoice_price_id(invoice: Any) -> str | None:
    """The Stripe Price id billed on a subscription invoice's plan line.

    Newer API versions replace the line's ``price``/``plan`` object with a
    ``pricing.price_details.price`` id string.
    """
    line = StripeService.invoice_plan_line(invoice)
    if line is None:
        return None
    price = line.get("price") or line.get("plan") or {}
    if price.get("id"):
        return price.get("id")
    pricing = line.get("pricing") or {}
    return (pricing.get("price_details") or {}).get("price")


def _subscription_period(
    subscription: Any,
) -> tuple[datetime | None, datetime | None]:
    """The live billing period of a Stripe subscription.

    Since API version 2025-03-31 (basil) Stripe carries the period on each
    subscription item, not on the subscription; older payloads still have it
    top-level.  Read the item first, fall back to the top level.
    """
    items = (subscription.get("items") or {}).get("data") or []
    item = items[0] if items else {}
    start = item.get("current_period_start") or subscription.get("current_period_start")
    end = item.get("current_period_end") or subscription.get("current_period_end")
    return _ts(start), _ts(end)


_PERIOD_REFILL_CONCURRENCY = 8


def missing_period(sub: CarrierSubscription | None) -> bool:
    """A Stripe-backed subscription whose stored billing period is incomplete."""
    return bool(
        sub
        and sub.stripe_subscription_id
        and (sub.current_period_end is None or sub.current_period_start is None)
    )


async def refill_missing_periods(
    db: AsyncSession, subs: list[CarrierSubscription]
) -> tuple[int, int]:
    """Re-read the billing period from Stripe for subs that lost it.

    Repairs rows written before :func:`_subscription_period` read the item-level
    period; the admin clients list runs it over each page it serves.  Only subs
    passing :func:`missing_period` are fetched, so once repaired they cost nothing.
    Returns ``(fixed, failed)``; a Stripe failure is logged, never raised.
    """
    targets = [s for s in subs if missing_period(s)]
    if not targets:
        return 0, 0
    stripe = get_stripe_service()
    if not stripe.configured:
        return 0, 0

    gate = asyncio.Semaphore(_PERIOD_REFILL_CONCURRENCY)

    async def _fetch(sub: CarrierSubscription) -> dict | None:
        async with gate:
            try:
                return _to_plain(
                    await asyncio.to_thread(
                        stripe.get_subscription, sub.stripe_subscription_id
                    )
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "stripe_period_refill_fetch_failed",
                    user_id=sub.user_id,
                    stripe_subscription_id=sub.stripe_subscription_id,
                )
                return None

    fetched = await asyncio.gather(*(_fetch(s) for s in targets))
    fixed = failed = 0
    for sub, stripe_sub in zip(targets, fetched, strict=True):
        start, end = _subscription_period(stripe_sub) if stripe_sub else (None, None)
        if end is None:
            failed += 1
            continue
        sub.current_period_start = start or sub.current_period_start
        sub.current_period_end = end
        db.add(sub)
        fixed += 1
    if fixed:
        await db.commit()
        logger.info("stripe_period_refilled", fixed=fixed, failed=failed)
    return fixed, failed


def _subscription_price_id(subscription: Any) -> str | None:
    items = (subscription.get("items") or {}).get("data") or []
    if items:
        return (items[0].get("price") or {}).get("id")
    return None


async def _reconcile_tier_from_invoice(
    db: AsyncSession, sub: CarrierSubscription, invoice: Any
) -> None:
    """Point the local ``tier_id`` at the tier the invoice was actually billed at.

    A scheduled upgrade's price is pushed to Stripe **when it is scheduled**
    (``subscription_billing._sync_stripe_price``, ``proration_behavior="none"``),
    so by the time the renewal invoice is paid it already reflects the new tier.
    Here we just advance the stored tier to match the invoice's price and clear a
    scheduled upgrade once it has been billed.  If a schedule-time Stripe sync had
    failed, the invoice is still at the old tier — the pending upgrade is left in
    place and re-synced on the next evaluation (self-healing).
    """
    price_id = _invoice_price_id(invoice)
    if price_id:
        billed_tier = await _tier_by_price_id(db, price_id)
        if billed_tier is not None:
            if billed_tier.id != sub.tier_id:
                sub.tier_id = billed_tier.id
            # Self-heal the interval from the price the invoice actually billed.
            sub.billing_interval = _interval_for_price_id(billed_tier, price_id)

    # Clear a scheduled upgrade that has now been billed (tier caught up to it).
    if sub.scheduled_tier_id is not None and sub.scheduled_tier_id == sub.tier_id:
        sub.scheduled_tier_id = None
        sub.scheduled_change_at = None
        sub.scheduled_change_notified_at = None

    await sub.save(db)
    logger.info(
        "subscription_tier_reconciled", user_id=sub.user_id, tier_id=sub.tier_id
    )


async def _complete_onboarding_step(
    db: AsyncSession, carrier_id: int, step: OnboardingStep
) -> None:
    """Idempotently mark an onboarding step complete for a carrier (best-effort)."""
    try:
        # Savepoint: a failure undoes only this step, not the activation the
        # caller has already committed. The row is read under the same lock the
        # onboarding endpoints take, so a step they record meanwhile is kept.
        async with db.begin_nested():
            state = await get_or_create_state(db, carrier_id, lock=True)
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
            db.add(state)
        await db.commit()
    except Exception:  # noqa: BLE001
        logger.warning("onboarding_step_complete_failed", carrier_id=carrier_id)
