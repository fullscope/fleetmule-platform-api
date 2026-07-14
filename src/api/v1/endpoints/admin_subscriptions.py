"""Admin subscriptions router — super-admin per-client discounts + payment history.

Mounted at:
- ``GET  /api/v1/admin/subscription/clients``                        — client overview
- ``GET  /api/v1/admin/subscription/clients/{user_id}/discount``     — read a discount
- ``PUT  /api/v1/admin/subscription/clients/{user_id}/discount``     — set a discount
- ``GET  /api/v1/admin/subscription/clients/{user_id}/custom-price`` — read custom price
- ``PUT  /api/v1/admin/subscription/clients/{user_id}/custom-price`` — set custom price
- ``GET  /api/v1/admin/subscription/payments``                       — payment history

Requires the ``super_admin`` system role; hidden from the MCP surface.
"""

from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Path, Query, status
from fleetmule_core.integrations.stripe import get_stripe_service
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.subscription import (
    CarrierSubscription,
    SubscriptionStatus,
    SubscriptionTier,
)
from fleetmule_core.models.user import User
from fleetmule_core.services import audit_service, notification_service
from fleetmule_core.services.billing import balance_service, subscription_service
from sqlalchemy import distinct
from sqlmodel import select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.subscription import (
    AdminCancelSubscriptionResult,
    AdminClientSubscriptionRead,
    ClientCustomPriceRead,
    ClientCustomPriceUpdate,
    ClientDiscountRead,
    ClientDiscountUpdate,
    SubscriptionPaymentAdminRead,
    SubscriptionPaymentMetrics,
    SubscriptionPaymentsResponse,
)
from src.services import subscription_billing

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
# Client overview (drives the discount admin page)
# ---------------------------------------------------------------------------
@router.get("/subscription/clients", response_model=list[AdminClientSubscriptionRead])
async def list_subscription_clients(
    db: AsyncSessionDep, current_user: SuperAdminUser
) -> Any:
    """List all carrier owners with their current tier, discount, and truck count."""
    owner_ids = list(
        (
            await db.exec(
                select(distinct(Carrier.owner_id)).where(
                    Carrier.owner_id.is_not(None),
                    Carrier.deleted_at.is_(None),
                )
            )
        ).all()
    )
    if not owner_ids:
        return []

    tiers = await subscription_service.get_or_seed_tiers(db)
    tier_by_id = {t.id: t for t in tiers}

    users = {
        u.id: u
        for u in (await db.exec(select(User).where(User.id.in_(owner_ids)))).all()
    }
    subs = {
        s.user_id: s
        for s in (
            await db.exec(
                select(CarrierSubscription).where(
                    CarrierSubscription.user_id.in_(owner_ids)
                )
            )
        ).all()
    }

    rows: list[AdminClientSubscriptionRead] = []
    for owner_id in owner_ids:
        sub = subs.get(owner_id)
        tier = tier_by_id.get(sub.tier_id) if sub and sub.tier_id else None
        # One row carries both the discount and any custom price for this owner.
        pricing = await subscription_service.get_discount(db, owner_id)
        discount_cents = pricing.discount_cents if pricing else 0
        truck_count = await subscription_service.count_owner_trucks(db, owner_id)
        base = tier.price_cents if tier else 0
        rows.append(
            AdminClientSubscriptionRead(
                user_id=owner_id,
                name=_full_name(users.get(owner_id)),
                email=users.get(owner_id).email if users.get(owner_id) else None,
                status=str(sub.status) if sub else None,
                tier_name=tier.name if tier else None,
                truck_count=truck_count,
                discount_cents=discount_cents,
                base_price_cents=base,
                effective_price_cents=subscription_service.effective_price_cents(
                    tier, discount_cents
                ),
                custom_price_cents=pricing.custom_price_cents if pricing else None,
                custom_annual_price_cents=(
                    pricing.custom_annual_price_cents if pricing else None
                ),
                current_period_end=sub.current_period_end if sub else None,
            )
        )

    log.info("admin_subscription_clients_read", user_id=current_user.id)
    return rows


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
        note=discount.note,
        updated_by=discount.updated_by,
        updated_at=discount.updated_at,
    )


# ---------------------------------------------------------------------------
# Per-client custom price (absolute negotiated monthly / annual price)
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
    """Return the per-client custom monthly/annual price (null if unset)."""
    row = await subscription_service.get_custom_price(db, user_id)
    if row is None:
        return ClientCustomPriceRead(user_id=user_id)
    return ClientCustomPriceRead(
        user_id=row.user_id,
        custom_price_cents=row.custom_price_cents,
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
    """
    owner = await User.find(db, user_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="User not found")

    row = await subscription_service.set_custom_price(
        db,
        user_id,
        monthly_cents=body.custom_price_cents,
        annual_cents=body.custom_annual_price_cents,
        updated_by=current_user.id,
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
            "custom_annual_price_cents": row.custom_annual_price_cents,
        },
    )

    log.info(
        "admin_subscription_custom_price_updated",
        user_id=current_user.id,
        target_user_id=user_id,
        custom_price_cents=row.custom_price_cents,
        custom_annual_price_cents=row.custom_annual_price_cents,
    )
    return ClientCustomPriceRead(
        user_id=row.user_id,
        custom_price_cents=row.custom_price_cents,
        custom_annual_price_cents=row.custom_annual_price_cents,
        updated_by=row.updated_by,
        updated_at=row.updated_at,
    )


# ---------------------------------------------------------------------------
# Cancel a client's subscription (immediate + prorated card refund)
# ---------------------------------------------------------------------------
@router.post(
    "/subscription/clients/{user_id}/cancel",
    response_model=AdminCancelSubscriptionResult,
)
async def cancel_client_subscription(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    user_id: int = Path(...),
) -> Any:
    """Cancel a client's subscription now and refund the unused period to the card.

    Super-admin only.  Cancels the Stripe subscription immediately (no further
    invoices), refunds the prorated remaining portion of the current period to
    the owner's card, and records the refund in payment history.
    """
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
        result = await subscription_billing.cancel_and_refund(db, sub)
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
