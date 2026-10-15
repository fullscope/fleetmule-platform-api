"""Admin subscriptions router — super-admin per-client pricing + payment history.

Mounted at:
- ``GET  /api/v1/admin/subscription/clients``                        — paginated,
  filterable client list (status / has-discount / has-free-use / has-custom-price,
  search, sort) with billing totals (lifetime collected + current MRR)
- ``GET  /api/v1/admin/subscription/clients/{user_id}/config``       — read full config
- ``PUT  /api/v1/admin/subscription/clients/{user_id}/config``       — set discount(+period),
  custom price, free-use window, and prepaid-balance floor in one call (drives
  the admin detail drawer)
- ``GET  /api/v1/admin/subscription/clients/{user_id}/discount``     — read a discount
- ``PUT  /api/v1/admin/subscription/clients/{user_id}/discount``     — set a discount
- ``GET  /api/v1/admin/subscription/clients/{user_id}/custom-price`` — read custom price
- ``PUT  /api/v1/admin/subscription/clients/{user_id}/custom-price`` — set custom price
  (both PUTs above apply the price to a live subscription immediately — see
  ``set_client_config``)
- ``POST /api/v1/admin/subscription/clients/{user_id}/cancel``       — cancel now,
  with or without a prorated refund
- ``GET  /api/v1/admin/subscription/payments``                       — payment history

Requires the ``super_admin`` system role; hidden from the MCP surface.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import ceil
from typing import Any, Literal

import structlog
from fastapi import APIRouter, Body, HTTPException, Path, Query, status
from fleetmule_core.integrations.stripe import get_stripe_service
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.driver import Vehicle, VehicleStatus, VehicleType
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    ClientDiscount,
    SubscriptionInterval,
    SubscriptionPayment,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.models.user import User
from fleetmule_core.services import audit_service, notification_service
from fleetmule_core.services.billing import (
    balance_service,
    delinquency_service,
    subscription_service,
)
from sqlalchemy import distinct, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.subscription import (
    AdminCancelSubscriptionRequest,
    AdminCancelSubscriptionResult,
    AdminClientSubscriptionPage,
    AdminClientSubscriptionRead,
    ClientConfigRead,
    ClientConfigUpdate,
    ClientCustomPriceRead,
    ClientCustomPriceUpdate,
    ClientDiscountRead,
    ClientDiscountUpdate,
    SubscriptionPaymentAdminRead,
    SubscriptionPaymentMetrics,
    SubscriptionPaymentsResponse,
)
from src.services import subscription_billing, subscription_webhook

log = structlog.get_logger()

router = APIRouter()


def _month_bounds(month_str: str | None) -> tuple[datetime, datetime, str]:
    """Return (start, end, 'YYYY-MM') for the requested month (default: current)."""
    if month_str:
        try:
            first = datetime.strptime(month_str, "%Y-%m").date().replace(day=1)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid month format. Use YYYY-MM.",
            ) from exc
    else:
        first = datetime.now(UTC).date().replace(day=1)
    if first.month == 12:
        nxt = date(first.year + 1, 1, 1)
    else:
        nxt = date(first.year, first.month + 1, 1)
    start = datetime(first.year, first.month, first.day, tzinfo=UTC)
    end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=UTC)
    return start, end, first.strftime("%Y-%m")


def _full_name(user: User | None) -> str | None:
    if user is None:
        return None
    name = " ".join(p for p in [user.first_name, user.last_name] if p).strip()
    return name or user.email


# ---------------------------------------------------------------------------
# Client overview (drives the subscriptions admin page)
# ---------------------------------------------------------------------------
def _monthly_mrr_cents(
    sub: CarrierSubscription | None,
    tier: SubscriptionTier | None,
    pricing: ClientDiscount | None,
) -> int:
    """Current monthly recurring revenue for a client (0 unless actively billing).

    Normalizes a longer cadence to a monthly figure (quarterly ÷ 3, annual ÷ 12)
    so MRR is comparable across intervals.  Uses the client's *active*
    (period-aware) discount for a standard tier and the absolute custom price for
    a custom subscription.
    """
    if sub is None or str(sub.status) != str(SubscriptionStatus.active):
        return 0
    interval = sub.billing_interval
    if sub.is_custom_price:
        amount = subscription_service.custom_price_for_interval(pricing, interval) or 0
    elif tier is not None:
        amount = subscription_service.effective_price_cents(
            tier, subscription_service.active_discount_cents(pricing), interval
        )
    else:
        return 0
    return amount // subscription_service.months_per_interval(interval)


def _client_filters(
    q: str | None,
    status_filter: str | None,
    has_discount: bool | None,
    has_free_use: bool | None,
    has_custom_price: bool | None,
) -> list[Any]:
    """SQL predicates for the admin client list (applied to count + page query)."""
    filters: list[Any] = []
    if q:
        like = f"%{q.strip()}%"
        filters.append(
            or_(
                User.email.ilike(like),
                User.first_name.ilike(like),
                User.last_name.ilike(like),
            )
        )
    if status_filter:
        # "unsubscribed" = never successfully subscribed: no subscription row at
        # all, or a row still stuck in Stripe's ``incomplete`` state.
        if status_filter in ("unsubscribed", "none"):
            filters.append(
                or_(
                    CarrierSubscription.id.is_(None),
                    CarrierSubscription.status == SubscriptionStatus.incomplete,
                )
            )
        else:
            filters.append(CarrierSubscription.status == status_filter)
    if has_discount:
        filters.append(ClientDiscount.discount_cents > 0)
    if has_free_use:
        filters.append(
            or_(
                ClientDiscount.free_use_start_at.is_not(None),
                ClientDiscount.free_use_end_at.is_not(None),
            )
        )
    if has_custom_price:
        filters.append(
            or_(
                ClientDiscount.custom_price_cents.is_not(None),
                ClientDiscount.custom_quarterly_price_cents.is_not(None),
                ClientDiscount.custom_annual_price_cents.is_not(None),
            )
        )
    return filters


@router.get("/subscription/clients", response_model=AdminClientSubscriptionPage)
async def list_subscription_clients(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    q: str | None = Query(
        default=None, max_length=200, description="Search name/email."
    ),
    status_filter: str | None = Query(
        default=None,
        alias="status",
        description=(
            "Subscription status, or 'unsubscribed' for owners who never "
            "successfully subscribed (no row or Stripe-incomplete)."
        ),
    ),
    has_discount: bool | None = Query(default=None),
    has_free_use: bool | None = Query(default=None),
    has_custom_price: bool | None = Query(default=None),
    sort_by: Literal["name", "status", "collected", "renews"] = Query(
        default="collected"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=50, ge=1, le=100),
) -> Any:
    """Paginated, filterable list of carrier owners with pricing + billing totals.

    Filters (``status``/``has_discount``/``has_free_use``/``has_custom_price``) and
    sorting run in SQL; the page's rows are then enriched with batched truck counts
    and per-row MRR (bounded to the page size, so no unbounded N+1).
    """
    owner_ids_subq = select(distinct(Carrier.owner_id)).where(
        Carrier.owner_id.is_not(None),
        Carrier.deleted_at.is_(None),
    )
    filters = _client_filters(
        q, status_filter, has_discount, has_free_use, has_custom_price
    )

    # Lifetime collected per owner (all paid payments) — for the column + sort.
    collected_subq = (
        select(
            SubscriptionPayment.user_id.label("uid"),
            func.coalesce(func.sum(SubscriptionPayment.amount_cents), 0).label(
                "collected"
            ),
        )
        .where(SubscriptionPayment.status == "paid")
        .group_by(SubscriptionPayment.user_id)
        .subquery()
    )
    collected_col = func.coalesce(collected_subq.c.collected, 0)

    def _joined(stmt: Any) -> Any:
        return (
            stmt.where(User.id.in_(owner_ids_subq))
            .outerjoin(CarrierSubscription, CarrierSubscription.user_id == User.id)
            .outerjoin(ClientDiscount, ClientDiscount.user_id == User.id)
            .where(*filters)
        )

    # Total (distinct owners; the joins are 1:1 on user_id).
    total = int(
        (
            await db.exec(
                _joined(select(func.count(distinct(User.id))).select_from(User))
            )
        ).one()
        or 0
    )

    # Page query.
    stmt = _joined(
        select(User, CarrierSubscription, ClientDiscount, collected_col).outerjoin(
            collected_subq, collected_subq.c.uid == User.id
        )
    )
    sort_col = {
        "name": func.lower(func.coalesce(User.first_name, User.email)),
        "status": CarrierSubscription.status,
        "collected": collected_col,
        "renews": CarrierSubscription.current_period_end,
    }[sort_by]
    stmt = (
        stmt.order_by(
            sort_col.asc() if sort_order == "asc" else sort_col.desc(),
            User.id.asc(),
        )
        .offset((page - 1) * size)
        .limit(size)
    )

    rows = (await db.exec(stmt)).all()

    # Self-heal renew dates lost to the pre-basil webhook read: only this
    # page's Stripe-backed rows that are missing a period hit Stripe.
    await subscription_webhook.refill_missing_periods(
        db, [r[1] for r in rows if r[1] is not None]
    )

    # Enrich the page: batched truck counts + tier catalog for MRR.
    page_owner_ids = [r[0].id for r in rows]
    truck_by_owner: dict[int, int] = {}
    if page_owner_ids:
        truck_rows = (
            await db.exec(
                select(Carrier.owner_id, func.count(Vehicle.id))
                .join(Vehicle, Vehicle.client_id == Carrier.id)
                .where(
                    Carrier.owner_id.in_(page_owner_ids),
                    Carrier.deleted_at.is_(None),
                    Vehicle.type == VehicleType.tractor,
                    Vehicle.status == VehicleStatus.active,
                    Vehicle.archived_at.is_(None),
                )
                .group_by(Carrier.owner_id)
            )
        ).all()
        truck_by_owner = {r[0]: int(r[1]) for r in truck_rows}

    tiers = await subscription_service.get_or_seed_tiers(db)
    tier_by_id = {t.id: t for t in tiers}

    # Prepaid balance + delinquency stage per owner (batched — no N+1).  The
    # delinquency flow is a single global step list; a null/unknown stored step
    # id resolves to the first (Active) step, mirroring delinquency_service.
    billing_by_owner: dict[int, UserBillingAccount] = {}
    if page_owner_ids:
        billing_rows = (
            await db.exec(
                select(UserBillingAccount).where(
                    UserBillingAccount.user_id.in_(page_owner_ids)
                )
            )
        ).all()
        billing_by_owner = {a.user_id: a for a in billing_rows}
    delinquency_steps = await delinquency_service.get_or_seed_flow(db)
    step_by_id = {s.id: s for s in delinquency_steps}
    first_step = delinquency_steps[0] if delinquency_steps else None

    items: list[AdminClientSubscriptionRead] = []
    for user, sub, pricing, collected in rows:
        account = billing_by_owner.get(user.id)
        stage = (
            (step_by_id.get(account.delinquency_step_id) or first_step)
            if account is not None
            else None
        )
        tier = tier_by_id.get(sub.tier_id) if sub and sub.tier_id else None
        active_discount = subscription_service.active_discount_cents(pricing)
        items.append(
            AdminClientSubscriptionRead(
                user_id=user.id,
                name=_full_name(user),
                email=user.email,
                status=str(sub.status) if sub else None,
                tier_name=tier.name if tier else None,
                billing_interval=str(sub.billing_interval) if sub else None,
                is_custom_price=bool(sub and sub.is_custom_price),
                has_stripe_subscription=bool(sub and sub.stripe_subscription_id),
                truck_count=truck_by_owner.get(user.id, 0),
                discount_cents=pricing.discount_cents if pricing else 0,
                discount_active=active_discount > 0,
                discount_start_at=pricing.discount_start_at if pricing else None,
                discount_end_at=pricing.discount_end_at if pricing else None,
                base_price_cents=tier.price_cents if tier else 0,
                effective_price_cents=subscription_service.effective_price_cents(
                    tier, active_discount
                ),
                custom_price_cents=pricing.custom_price_cents if pricing else None,
                custom_quarterly_price_cents=(
                    pricing.custom_quarterly_price_cents if pricing else None
                ),
                custom_annual_price_cents=(
                    pricing.custom_annual_price_cents if pricing else None
                ),
                has_custom_price=bool(
                    pricing
                    and (
                        pricing.custom_price_cents
                        or pricing.custom_quarterly_price_cents
                        or pricing.custom_annual_price_cents
                    )
                ),
                min_balance_cents=subscription_service.client_min_balance_cents(
                    pricing
                ),
                total_collected_cents=int(collected or 0),
                current_mrr_cents=_monthly_mrr_cents(sub, tier, pricing),
                free_use_active=subscription_service.free_use_active(pricing),
                free_use_until=subscription_service.free_use_until(pricing),
                current_period_end=sub.current_period_end if sub else None,
                balance_cents=account.balance_cents if account else None,
                auto_topup_enabled=bool(account and account.auto_topup_enabled),
                delinquency_stage=stage.name if stage else None,
                delinquency_blocks_charges=bool(stage and stage.blocks_charges),
                delinquency_blocks_platform=bool(stage and stage.blocks_platform),
            )
        )

    log.info("admin_subscription_clients_read", user_id=current_user.id, total=total)
    return AdminClientSubscriptionPage(
        items=items,
        total=total,
        page=page,
        size=size,
        pages=ceil(total / size) if size else 0,
    )


# ---------------------------------------------------------------------------
# Per-client discount
# ---------------------------------------------------------------------------
@router.get(
    "/subscription/clients/{user_id}/discount", response_model=ClientDiscountRead
)
async def get_client_discount(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    user_id: int = Path(...),
) -> Any:
    """Return the per-client discount for *user_id* (zero if unset)."""
    discount = await subscription_service.get_discount(db, user_id)
    if discount is None:
        return ClientDiscountRead(user_id=user_id, discount_cents=0)
    return ClientDiscountRead(
        user_id=discount.user_id,
        discount_cents=discount.discount_cents,
        discount_start_at=discount.discount_start_at,
        discount_end_at=discount.discount_end_at,
        note=discount.note,
        updated_by=discount.updated_by,
        updated_at=discount.updated_at,
    )


@router.put(
    "/subscription/clients/{user_id}/discount", response_model=ClientDiscountRead
)
async def set_client_discount(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: ClientDiscountUpdate,
    user_id: int = Path(...),
) -> Any:
    """Set/update the per-client subscription discount (super_admin only).

    Records an audit entry and notifies the owner of the change.
    """
    owner = await User.find(db, user_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="User not found")

    discount = await subscription_service.set_discount(
        db,
        user_id,
        discount_cents=body.discount_cents,
        start_at=body.discount_start_at,
        end_at=body.discount_end_at,
        note=body.note,
        updated_by=current_user.id,
    )

    await audit_service.record(
        db,
        actor=current_user,
        action="subscription.discount.updated",
        target_type="client_discount",
        target_id=discount.id,
        metadata={"user_id": user_id, "discount_cents": discount.discount_cents},
    )

    # Notify the owner (best-effort — never block the config write).
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if carrier_ids:
            await notification_service.notify_subscription_discount_applied(
                client_id=carrier_ids[0],
                discount_cents=discount.discount_cents,
                db=db,
            )
            await db.commit()
    except Exception:  # noqa: BLE001
        log.warning("discount_notify_failed", user_id=user_id)

    log.info(
        "admin_subscription_discount_updated",
        user_id=current_user.id,
        target_user_id=user_id,
        discount_cents=discount.discount_cents,
    )
    return ClientDiscountRead(
        user_id=discount.user_id,
        discount_cents=discount.discount_cents,
        discount_start_at=discount.discount_start_at,
        discount_end_at=discount.discount_end_at,
        note=discount.note,
        updated_by=discount.updated_by,
        updated_at=discount.updated_at,
    )


# ---------------------------------------------------------------------------
# Consolidated per-client config (drives the admin detail drawer)
# ---------------------------------------------------------------------------
def _is_live_sub(sub: CarrierSubscription | None) -> bool:
    """True when *sub* is a billable Stripe subscription we can change in place."""
    return bool(
        sub
        and sub.stripe_subscription_id
        and sub.status in (SubscriptionStatus.active, SubscriptionStatus.past_due)
    )


def _custom_price_for_sub(
    row: ClientDiscount | None, sub: CarrierSubscription | None
) -> int | None:
    """The client's custom price for the interval *sub* is billed on."""
    if sub is None:
        return None
    return subscription_service.custom_price_for_interval(row, sub.billing_interval)


# The ``ClientConfigUpdate`` / ``ClientCustomPriceUpdate`` field carrying each
# cadence's custom price, so the "what is this save doing to the interval they
# are billed on" checks below read one mapping instead of three branches.
_CUSTOM_PRICE_FIELD = {
    SubscriptionInterval.month: "custom_price_cents",
    SubscriptionInterval.quarter: "custom_quarterly_price_cents",
    SubscriptionInterval.year: "custom_annual_price_cents",
}


def _incoming_custom_price(
    sub: CarrierSubscription | None, body: ClientConfigUpdate | ClientCustomPriceUpdate
) -> int | None:
    """The custom price this save sets for the interval *sub* is billed on."""
    interval = (
        SubscriptionInterval(sub.billing_interval)
        if sub is not None
        else SubscriptionInterval.month
    )
    return getattr(body, _CUSTOM_PRICE_FIELD[interval])


def _custom_cents_after_save(
    sub: CarrierSubscription | None, body: ClientConfigUpdate | ClientCustomPriceUpdate
) -> int | None:
    """The amount this save stores for the interval *sub* is billed on.

    Read off the body the way ``set_custom_price`` stores it (a value <= 0 is
    no offer), so Stripe can be moved before anything is written.
    """
    value = _incoming_custom_price(sub, body)
    return value if value and value > 0 else None


def _clears_active_custom_interval(
    sub: CarrierSubscription | None, body: ClientConfigUpdate | ClientCustomPriceUpdate
) -> bool:
    """True when this config clears the custom price an ACTIVE custom subscription
    is billed on — the trigger to cancel that subscription.

    Scoped to the subscription's own ``billing_interval``: zeroing the monthly
    custom price only cancels a client who is on the monthly custom plan, and
    leaves a quarterly or annual one untouched.  A
    client on a standard tier is never cancelled by this — they aren't billed on
    the custom price, so clearing it only withdraws the offer.
    """
    if sub is None or not sub.is_custom_price or not _is_live_sub(sub):
        return False
    return not _incoming_custom_price(sub, body)  # None or 0 clears the offer


def _effective_custom_price_body(
    body: ClientConfigUpdate, existing: ClientDiscount | None
) -> ClientConfigUpdate:
    """Resolve ``body``'s custom-price fields against what is already stored.

    ``ClientConfigUpdate``'s three ``custom_*_price_cents`` fields
    default to ``None`` so a partial body (say, only ``min_balance_cents``)
    still validates — but ``None`` is also the "clear this interval's offer"
    value, which for a client billed on it triggers an immediate cancel +
    refund. An **omitted** field must mean "leave this interval alone"; only
    a field the caller *explicitly* sent — including an explicit ``null`` or
    ``0`` — may mean "clear it". ``model_fields_set`` is what tells the two
    apart (a raw ``model_dump()`` cannot). ``ClientCustomPriceUpdate`` sidesteps
    this by making all three fields required, so it needs no such patch.
    """
    unset_updates: dict[str, int | None] = {}
    fields_set = body.model_fields_set
    for field in _CUSTOM_PRICE_FIELD.values():
        if field not in fields_set:
            unset_updates[field] = getattr(existing, field) if existing else None
    return body.model_copy(update=unset_updates) if unset_updates else body


async def _cancel_for_cleared_custom_price(
    db: AsyncSessionDep,
    *,
    actor: User,
    user_id: int,
    sub: CarrierSubscription,
) -> int:
    """Cancel + refund the custom subscription whose price was just cleared.

    The client can't be left billed on a price that no longer exists, so the
    subscription is cancelled immediately, the unused part of the current period
    is refunded to their card, and they're notified to pick a new plan (the
    ``select_plan`` onboarding step re-opens inside ``cancel_immediately``).
    Returns the refunded amount in cents.  Raises on Stripe failure so the whole
    save aborts with nothing half-applied.
    """
    if not get_stripe_service().configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stripe is not configured",
        )
    try:
        result = await subscription_billing.cancel_immediately(db, sub, refund=True)
    except Exception as exc:  # noqa: BLE001
        log.exception("config_custom_cancel_failed", target_user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not cancel the client's custom subscription",
        ) from exc
    refunded_cents = result["refunded_cents"]

    await audit_service.record(
        db,
        actor=actor,
        action="subscription.canceled",
        target_type="carrier_subscription",
        target_id=sub.id,
        metadata={
            "user_id": user_id,
            "reason": "custom_price_cleared",
            "refunded_cents": refunded_cents,
            "refund_issued": result["refund_issued"],
        },
    )
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if carrier_ids:
            await notification_service.notify_subscription_canceled(
                client_id=carrier_ids[0],
                tier_name="Custom plan",
                refunded_cents=refunded_cents,
                db=db,
            )
            await db.commit()
    except Exception:  # noqa: BLE001
        log.warning("config_custom_cancel_notify_failed", target_user_id=user_id)
    return refunded_cents


@dataclass(frozen=True)
class _Repriced:
    """What a Stripe re-price leaves for :func:`_record_custom_reprice`."""

    price_id: str | None
    interval: SubscriptionInterval
    next_billing_at: datetime | None


async def _apply_custom_price_to_sub(
    db: AsyncSession, *, user_id: int, sub: CarrierSubscription, new_cents: int
) -> _Repriced:
    """Put the client's live subscription on *new_cents* at Stripe, from their
    next billing.

    Handles both a straight re-price of an existing custom subscription and the
    switch of a standard-tier subscription onto the negotiated price (which also
    drops any pending truck-count auto-upgrade).  Stripe is changed with no
    proration, so the period they already paid for is untouched and the new
    amount first bills on the next invoice.  Raises on Stripe failure.

    Runs before the pricing setters store the amount, so a refusal stores
    nothing; :func:`_record_custom_reprice` runs after them.
    """
    if not get_stripe_service().configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stripe is not configured",
        )
    interval = SubscriptionInterval(sub.billing_interval)
    next_billing_at = sub.current_period_end
    try:
        price_id = await subscription_billing.apply_custom_price(
            db, sub, unit_amount_cents=new_cents
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("config_custom_reprice_failed", target_user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not update the custom subscription price",
        ) from exc
    return _Repriced(price_id, interval, next_billing_at)


async def _record_custom_reprice(
    db: AsyncSession,
    repriced: _Repriced,
    *,
    actor: User,
    user_id: int,
    sub: CarrierSubscription,
    new_cents: int,
    was_custom: bool,
    from_tier_name: str | None,
) -> None:
    """Memoize the re-price's Stripe Price, audit it and tell the owner.

    Called once the setters have stored *new_cents*: memoizing earlier is undone
    by ``set_custom_price``, which clears the memo when the amount changes, and
    the owner is told only about an amount that is stored.

    ``was_custom`` — whether they were already billed on a custom price before
    this save — is what separates the two cases, both in the audit reason and in
    the ``switched_to_custom`` flag the callers return, so the log and the
    response can never disagree.  ``from_tier_name`` only *names* the tier in the
    client's notice, and may be ``None`` on a switch whose tier row is missing.
    """
    row = await subscription_service.get_discount(db, user_id)
    if (
        repriced.price_id
        and row is not None
        and subscription_service.custom_price_for_interval(row, repriced.interval)
        == new_cents
    ):
        subscription_service.set_custom_stripe_price_id(
            row, repriced.interval, repriced.price_id
        )
        await row.save(db)

    await audit_service.record(
        db,
        actor=actor,
        action="subscription.custom_price.updated",
        target_type="carrier_subscription",
        target_id=sub.id,
        metadata={
            "user_id": user_id,
            "reason": "repriced_active" if was_custom else "switched_to_custom",
            "unit_amount_cents": new_cents,
            # The audit metadata wants the plain string; the client notice takes
            # the enum so an unrecognised cadence can't render as the wrong wording.
            "billing_interval": str(repriced.interval),
            "from_tier": from_tier_name,
        },
    )
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if carrier_ids:
            await notification_service.notify_subscription_price_changed(
                client_id=carrier_ids[0],
                amount_cents=new_cents,
                interval=repriced.interval,
                effective_at=repriced.next_billing_at,
                switched_from_tier=from_tier_name,
                db=db,
            )
            await db.commit()
    except Exception:  # noqa: BLE001
        log.warning("config_custom_reprice_notify_failed", target_user_id=user_id)


def _config_read(user: User, row: ClientDiscount | None) -> ClientConfigRead:
    return ClientConfigRead(
        user_id=user.id,
        name=_full_name(user),
        email=user.email,
        discount_cents=row.discount_cents if row else 0,
        discount_start_at=row.discount_start_at if row else None,
        discount_end_at=row.discount_end_at if row else None,
        custom_price_cents=row.custom_price_cents if row else None,
        custom_quarterly_price_cents=(
            row.custom_quarterly_price_cents if row else None
        ),
        custom_annual_price_cents=row.custom_annual_price_cents if row else None,
        free_use_start_at=row.free_use_start_at if row else None,
        free_use_end_at=row.free_use_end_at if row else None,
        min_balance_cents=subscription_service.client_min_balance_cents(row),
        note=row.note if row else None,
        updated_by=row.updated_by if row else None,
        updated_at=row.updated_at if row else None,
    )


@router.get("/subscription/clients/{user_id}/config", response_model=ClientConfigRead)
async def get_client_config(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    user_id: int = Path(...),
) -> Any:
    """Return the full per-client pricing config (discount+period, custom, free-use)."""
    user = await User.find(db, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    row = await subscription_service.get_discount(db, user_id)
    return _config_read(user, row)


@router.put("/subscription/clients/{user_id}/config", response_model=ClientConfigRead)
async def set_client_config(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: ClientConfigUpdate,
    user_id: int = Path(...),
) -> Any:
    """Set the client's discount(+period), custom price, free-use window, and
    prepaid-balance floor at once.

    One round-trip for the config drawer.  Persists via the individual core
    setters (so the same normalization/Stripe-price invalidation applies), records
    an audit entry, and notifies the owner of the discount amount.

    For a client with a **live subscription**, the custom price is not just
    offered — it is pushed to their Stripe subscription as part of this save:

    * **Set or changed to a non-zero amount** → the subscription is moved onto
      that amount with no proration, so the period they already paid for is
      untouched and the new price first bills on their next billing date.  A
      client on a standard tier is switched off it (dropping any pending
      truck-count auto-upgrade); one already on a custom price is simply
      re-priced.  The owner is notified either way.
    * **Cleared (→ 0/null)** for a client billed on that custom price → the
      subscription is cancelled immediately, the unused part of the current
      period is refunded to their card, and they're notified to choose a new
      plan.  They can't be left on a price that no longer exists.
    * Clearing a custom price a client is **not** billed on (they're on a tier,
      or on another interval) only withdraws the offer — nothing is cancelled.

    Stripe is touched only when *this save changes the stored amount* for their
    interval — re-saving the drawer, or editing an unrelated field while an old
    offer sits in the row, never moves a client off their tier.  Returns
    ``canceled_subscription``
    /``refunded_cents``/``repriced_subscription``/``switched_to_custom`` so the UI
    can report what happened — the web drawer confirms both the cancelling and
    the re-pricing case before saving.

    This is a **full replace**, not a patch: every field the body omits is reset
    to its default, so an omitted ``min_balance_cents`` clears a negotiated credit
    limit just as an omitted ``free_use_*`` clears a free-use grant.  The drawer
    always sends the client's complete config; a partial body will drop terms.

    The three ``custom_*_price_cents`` fields are the one exception:
    omitting one means "leave that interval's custom price as it is", never
    "clear it" — clearing the interval a live custom subscription is billed on
    cancels + refunds it, and a partial body (e.g. one that only touches
    ``min_balance_cents``) must not do that as a side effect. Send an explicit
    ``null``/``0`` to actually clear one. See ``_effective_custom_price_body``.
    """
    user = await User.find(db, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    # Detect + perform the cancel FIRST (before mutating pricing) so a Stripe
    # failure aborts the whole save with nothing half-applied.
    sub = await subscription_service.get_subscription(db, user_id)
    discount_row = await subscription_service.get_discount(db, user_id)
    # An omitted custom-price field means "unchanged" — resolve it against the
    # stored row before it drives either the cancel decision below or the
    # pricing write further down.
    body = _effective_custom_price_body(body, discount_row)
    # Snapshot of what this client is billed on *before* this save (captured by
    # value so a later write can't move it) — drives the clear→cancel and
    # set/change→apply branches below.
    sub_is_live = _is_live_sub(sub)
    was_custom = bool(sub_is_live and sub.is_custom_price)
    old_custom_cents = _custom_price_for_sub(discount_row, sub) if sub_is_live else None
    # The tier they'd be moved off if the custom price is applied (None when they
    # are already on a custom price) — names the plan in the client's notice.
    from_tier_name: str | None = None
    if sub_is_live and not was_custom and sub.tier_id:
        from_tier = await SubscriptionTier.find(db, sub.tier_id)
        from_tier_name = from_tier.name if from_tier else None

    canceled_subscription = False
    refunded_cents = 0
    repriced: _Repriced | None = None
    repriced_subscription = False
    switched_to_custom = False
    if _clears_active_custom_interval(sub, body):
        refunded_cents = await _cancel_for_cleared_custom_price(
            db, actor=current_user, user_id=user_id, sub=sub
        )
        canceled_subscription = True

    # A non-zero custom price is pushed to the live Stripe subscription right
    # away rather than only being offered at the next checkout — either as a
    # re-price of an existing custom subscription, or as a switch off a standard
    # tier (which also drops a pending truck-count auto-upgrade).  Gated on *this
    # save changing the stored amount*, never on the client's current plan: a
    # tier client whose row already carries an old custom offer must not be
    # migrated onto it by an unrelated edit (this is a full-replace body, so the
    # drawer echoes the offer back on every save).
    # (A clear→cancel already ran above and is mutually exclusive.)
    # Before the setters, which commit: if Stripe refuses, nothing is stored,
    # so a retry still sees the change and tries Stripe again.
    new_custom_cents = _custom_cents_after_save(sub, body) if sub_is_live else None
    if (
        sub_is_live
        and not canceled_subscription
        and new_custom_cents
        and new_custom_cents != old_custom_cents
    ):
        repriced = await _apply_custom_price_to_sub(
            db, user_id=user_id, sub=sub, new_cents=new_custom_cents
        )
        repriced_subscription = True
        switched_to_custom = not was_custom

    await subscription_service.set_discount(
        db,
        user_id,
        discount_cents=body.discount_cents,
        start_at=body.discount_start_at,
        end_at=body.discount_end_at,
        note=body.note,
        updated_by=current_user.id,
    )
    await subscription_service.set_custom_price(
        db,
        user_id,
        monthly_cents=body.custom_price_cents,
        quarterly_cents=body.custom_quarterly_price_cents,
        annual_cents=body.custom_annual_price_cents,
        updated_by=current_user.id,
    )
    row = await subscription_service.set_free_use(
        db,
        user_id,
        start_at=body.free_use_start_at,
        end_at=body.free_use_end_at,
        updated_by=current_user.id,
    )
    old_floor = subscription_service.client_min_balance_cents(row)
    row = await subscription_service.set_min_balance(
        db,
        user_id,
        min_balance_cents=body.min_balance_cents,
        updated_by=current_user.id,
    )
    # A changed credit limit moves where this client's charge block sits, so
    # re-evaluate their delinquency step now instead of waiting for the daily
    # scan (best-effort — the pricing write must not fail on it).
    if subscription_service.client_min_balance_cents(row) != old_floor:
        try:
            await delinquency_service.evaluate_for_owner(db, user_id)
        except Exception:  # noqa: BLE001
            # evaluate_account commits as it goes, so a failure can leave the
            # session in a failed transaction — roll it back or the audit write
            # below 500s on a re-evaluation this endpoint treats as optional.
            # (The pricing writes above are already committed by their setters.)
            # The rollback expires every instance in the session, and reading an
            # expired attribute is IO the async session refuses, so reload what
            # the rest of the save reads.
            await db.rollback()
            for loaded in (current_user, user, sub):
                if loaded is not None:
                    await db.refresh(loaded)
            row = await subscription_service.get_discount(db, user_id)
            log.warning(
                "config_min_balance_reevaluate_failed",
                target_user_id=user_id,
                exc_info=True,
            )

    if repriced is not None:
        await _record_custom_reprice(
            db,
            repriced,
            actor=current_user,
            user_id=user_id,
            sub=sub,
            new_cents=new_custom_cents,
            was_custom=was_custom,
            from_tier_name=from_tier_name,
        )

    await audit_service.record(
        db,
        actor=current_user,
        action="subscription.config.updated",
        target_type="client_discount",
        target_id=row.id,
        metadata={
            "user_id": user_id,
            "discount_cents": row.discount_cents,
            "custom_price_cents": row.custom_price_cents,
            "custom_quarterly_price_cents": row.custom_quarterly_price_cents,
            "custom_annual_price_cents": row.custom_annual_price_cents,
            "free_use_start_at": (
                row.free_use_start_at.isoformat() if row.free_use_start_at else None
            ),
            "free_use_end_at": (
                row.free_use_end_at.isoformat() if row.free_use_end_at else None
            ),
            "min_balance_cents": row.min_balance_cents,
        },
    )

    # Notify the owner of the discount amount (best-effort — never block the write).
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if carrier_ids:
            await notification_service.notify_subscription_discount_applied(
                client_id=carrier_ids[0],
                discount_cents=row.discount_cents,
                db=db,
            )
            await db.commit()
    except Exception:  # noqa: BLE001
        log.warning("config_discount_notify_failed", user_id=user_id)

    log.info(
        "admin_subscription_config_updated",
        user_id=current_user.id,
        target_user_id=user_id,
        canceled_subscription=canceled_subscription,
        repriced_subscription=repriced_subscription,
        switched_to_custom=switched_to_custom,
    )
    read = _config_read(user, row)
    read.canceled_subscription = canceled_subscription
    read.refunded_cents = refunded_cents
    read.repriced_subscription = repriced_subscription
    read.switched_to_custom = switched_to_custom
    return read


# ---------------------------------------------------------------------------
# Per-client custom price (absolute negotiated monthly / quarterly / annual)
# ---------------------------------------------------------------------------
@router.get(
    "/subscription/clients/{user_id}/custom-price",
    response_model=ClientCustomPriceRead,
)
async def get_client_custom_price(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    user_id: int = Path(...),
) -> Any:
    """Return the per-client custom monthly/quarterly/annual price (null if unset)."""
    row = await subscription_service.get_custom_price(db, user_id)
    if row is None:
        return ClientCustomPriceRead(user_id=user_id)
    return ClientCustomPriceRead(
        user_id=row.user_id,
        custom_price_cents=row.custom_price_cents,
        custom_quarterly_price_cents=row.custom_quarterly_price_cents,
        custom_annual_price_cents=row.custom_annual_price_cents,
        updated_by=row.updated_by,
        updated_at=row.updated_at,
    )


@router.put(
    "/subscription/clients/{user_id}/custom-price",
    response_model=ClientCustomPriceRead,
)
async def set_client_custom_price(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    body: ClientCustomPriceUpdate,
    user_id: int = Path(...),
) -> Any:
    """Set/update the per-client absolute custom price (super_admin only).

    ``null``/0 for an interval clears that interval's offer.  Changing an amount
    invalidates the memoized Stripe Price so a fresh one is minted at checkout.

    Applies to a live subscription exactly as the config drawer's PUT does — a
    newly-set or changed amount moves the subscription onto it from the next
    billing date (switching a standard-tier client off their tier), clearing the
    amount the client is billed on cancels + refunds their subscription, and an
    unchanged amount touches nothing.  See ``set_client_config`` for the full
    contract; the result carries the same outcome flags.

    Both amounts are **required** in the body.  This is a full replace, and
    clearing the interval a client is billed on cancels them, so an omitted key
    must not read as "clear" — a caller that means to clear one sends it as
    ``null``.
    """
    owner = await User.find(db, user_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="User not found")

    # Same ordering as the config PUT: cancel before the pricing write so a
    # Stripe failure leaves nothing half-applied.
    sub = await subscription_service.get_subscription(db, user_id)
    sub_is_live = _is_live_sub(sub)
    was_custom = bool(sub_is_live and sub.is_custom_price)
    old_custom_cents = (
        _custom_price_for_sub(await subscription_service.get_discount(db, user_id), sub)
        if sub_is_live
        else None
    )
    from_tier_name: str | None = None
    if sub_is_live and not was_custom and sub.tier_id:
        from_tier = await SubscriptionTier.find(db, sub.tier_id)
        from_tier_name = from_tier.name if from_tier else None

    canceled_subscription = False
    refunded_cents = 0
    repriced: _Repriced | None = None
    repriced_subscription = False
    switched_to_custom = False
    if _clears_active_custom_interval(sub, body):
        refunded_cents = await _cancel_for_cleared_custom_price(
            db, actor=current_user, user_id=user_id, sub=sub
        )
        canceled_subscription = True

    # Same gate as the config PUT: only a change to the stored amount is pushed,
    # so a client on a standard tier is never migrated onto a stale offer. Also
    # the same order: Stripe before the setter commits, so a refusal stores
    # nothing and a retry tries Stripe again.
    new_custom_cents = _custom_cents_after_save(sub, body) if sub_is_live else None
    if (
        sub_is_live
        and not canceled_subscription
        and new_custom_cents
        and new_custom_cents != old_custom_cents
    ):
        repriced = await _apply_custom_price_to_sub(
            db, user_id=user_id, sub=sub, new_cents=new_custom_cents
        )
        repriced_subscription = True
        switched_to_custom = not was_custom

    row = await subscription_service.set_custom_price(
        db,
        user_id,
        monthly_cents=body.custom_price_cents,
        quarterly_cents=body.custom_quarterly_price_cents,
        annual_cents=body.custom_annual_price_cents,
        updated_by=current_user.id,
    )

    if repriced is not None:
        await _record_custom_reprice(
            db,
            repriced,
            actor=current_user,
            user_id=user_id,
            sub=sub,
            new_cents=new_custom_cents,
            was_custom=was_custom,
            from_tier_name=from_tier_name,
        )

    await audit_service.record(
        db,
        actor=current_user,
        action="subscription.custom_price.updated",
        target_type="client_discount",
        target_id=row.id,
        metadata={
            "user_id": user_id,
            "custom_price_cents": row.custom_price_cents,
            "custom_quarterly_price_cents": row.custom_quarterly_price_cents,
            "custom_annual_price_cents": row.custom_annual_price_cents,
        },
    )

    log.info(
        "admin_subscription_custom_price_updated",
        user_id=current_user.id,
        target_user_id=user_id,
        custom_price_cents=row.custom_price_cents,
        custom_quarterly_price_cents=row.custom_quarterly_price_cents,
        custom_annual_price_cents=row.custom_annual_price_cents,
        canceled_subscription=canceled_subscription,
        repriced_subscription=repriced_subscription,
        switched_to_custom=switched_to_custom,
    )
    return ClientCustomPriceRead(
        user_id=row.user_id,
        custom_price_cents=row.custom_price_cents,
        custom_quarterly_price_cents=row.custom_quarterly_price_cents,
        custom_annual_price_cents=row.custom_annual_price_cents,
        updated_by=row.updated_by,
        updated_at=row.updated_at,
        canceled_subscription=canceled_subscription,
        refunded_cents=refunded_cents,
        repriced_subscription=repriced_subscription,
        switched_to_custom=switched_to_custom,
    )


# ---------------------------------------------------------------------------
# Cancel a client's subscription (immediate, optional prorated card refund)
# ---------------------------------------------------------------------------
@router.post(
    "/subscription/clients/{user_id}/cancel",
    response_model=AdminCancelSubscriptionResult,
)
async def cancel_client_subscription(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    user_id: int = Path(...),
    body: AdminCancelSubscriptionRequest | None = Body(default=None),
) -> Any:
    """Cancel a client's subscription now, refunding the unused period or not.

    Super-admin only.  Cancels the Stripe subscription immediately (no further
    invoices).  With ``refund`` (the default, and what a body-less request
    gets) the prorated remaining portion of the current period goes back to the
    owner's card and is recorded in payment history; with ``refund: false``
    nothing is refunded.
    """
    refund = body.refund if body is not None else True
    sub = await subscription_service.get_subscription(db, user_id)
    if sub is None or not sub.stripe_subscription_id:
        raise HTTPException(status_code=404, detail="No subscription to cancel")
    if sub.status == SubscriptionStatus.canceled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Subscription is already canceled",
        )

    svc = get_stripe_service()
    if not svc.configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stripe is not configured",
        )

    try:
        result = await subscription_billing.cancel_immediately(db, sub, refund=refund)
    except subscription_billing.RefundUnavailable as exc:
        log.warning("admin_subscription_refund_unavailable", target_user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The payment for the current period could not be found at "
                "Stripe, so it cannot be refunded from here. Nothing was "
                "cancelled. Refund it in the Stripe dashboard and cancel "
                "without a refund, or try again."
            ),
        ) from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("admin_subscription_cancel_failed", target_user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not cancel the subscription",
        ) from exc

    await audit_service.record(
        db,
        actor=current_user,
        action="subscription.canceled",
        target_type="carrier_subscription",
        target_id=sub.id,
        metadata={
            "user_id": user_id,
            "refund_requested": refund,
            "refunded_cents": result["refunded_cents"],
            "refund_issued": result["refund_issued"],
        },
    )

    # Notify the owner (best-effort — never block the cancel/refund result).
    plan_name = "Custom plan" if sub.is_custom_price else None
    if sub.tier_id:
        tier = await SubscriptionTier.find(db, sub.tier_id)
        plan_name = tier.name if tier else None
    try:
        carrier_ids = await balance_service.list_owned_carrier_ids(db, user_id)
        if carrier_ids:
            await notification_service.notify_subscription_canceled(
                client_id=carrier_ids[0],
                tier_name=plan_name or "platform",
                refunded_cents=result["refunded_cents"],
                db=db,
            )
            await db.commit()
    except Exception:  # noqa: BLE001
        log.warning("subscription_cancel_notify_failed", target_user_id=user_id)

    log.info(
        "admin_subscription_canceled",
        user_id=current_user.id,
        target_user_id=user_id,
        refund_requested=refund,
        refunded_cents=result["refunded_cents"],
    )
    return AdminCancelSubscriptionResult(
        user_id=user_id,
        status=str(sub.status),
        refunded_cents=result["refunded_cents"],
        refund_issued=result["refund_issued"],
    )


# ---------------------------------------------------------------------------
# Payment history (month filter + metrics)
# ---------------------------------------------------------------------------
@router.get("/subscription/payments", response_model=SubscriptionPaymentsResponse)
async def list_subscription_payments(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    month: str | None = Query(
        default=None, description="Month YYYY-MM; defaults to current month."
    ),
) -> Any:
    """Return all subscription payments for a month with total metrics cards."""
    start, end, label = _month_bounds(month)
    payments = await subscription_service.list_payments(db, start=start, end=end)

    user_ids = {p.user_id for p in payments}
    users: dict[int, User] = {}
    if user_ids:
        users = {
            u.id: u
            for u in (await db.exec(select(User).where(User.id.in_(user_ids)))).all()
        }

    rows = [
        SubscriptionPaymentAdminRead(
            id=p.id,
            user_id=p.user_id,
            user_name=_full_name(users.get(p.user_id)),
            user_email=users.get(p.user_id).email if users.get(p.user_id) else None,
            tier_name=p.tier_name,
            amount_cents=p.amount_cents,
            discount_cents=p.discount_cents,
            status=p.status,
            period_start=p.period_start,
            period_end=p.period_end,
            paid_at=p.paid_at,
            created_at=p.created_at,
        )
        for p in payments
    ]

    paid = [p for p in payments if p.status == "paid"]
    metrics = SubscriptionPaymentMetrics(
        total_collected_cents=sum(p.amount_cents for p in paid),
        payment_count=len(paid),
        distinct_clients=len({p.user_id for p in paid}),
        failed_count=sum(1 for p in payments if p.status == "failed"),
    )

    log.info("admin_subscription_payments_read", user_id=current_user.id, month=label)
    return SubscriptionPaymentsResponse(month=label, metrics=metrics, payments=rows)
