"""Carrier-owner prepaid balance, saved cards, topups, and ledger.

Mounted globally at ``/api/v1/users/me/billing`` (not nested under a carrier):
the balance belongs to the carrier-owner *user*, and any MVR/PSP run in any of
their carriers debits it.  Access is gated by :func:`require_billing_manager`
(the owner, or a member holding both the Admin and Billing Manager roles).
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import stripe
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.integrations.stripe import StripeNotConfigured, get_stripe_service
from fleetmule_core.models.billing import LedgerEntry, Topup, TopupStatus
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.core.billing_constants import MIN_TOPUP_CENTS
from src.deps.rbac import require_billing_manager
from src.schemas.billing import (
    AutoTopupRead,
    AutoTopupUpdate,
    BalanceRead,
    BillingDetailsRead,
    BillingDetailsUpdate,
    LedgerEntryRead,
    PaymentMethodRead,
    ReceiptUrlRead,
    TopupCreate,
    TopupRead,
)
from src.services import billing_service

logger = structlog.get_logger()

router = APIRouter()

BillingManagerDep = Annotated[User, Depends(require_billing_manager)]


def _to_topup_read(topup: Topup) -> TopupRead:
    return TopupRead(
        id=topup.id,
        user_id=topup.user_id,
        amount_cents=topup.amount_cents,
        status=str(topup.status),
        is_auto=bool(topup.is_auto),
        stripe_payment_intent_id=topup.stripe_payment_intent_id,
        card_brand=topup.card_brand,
        card_last4=topup.card_last4,
        receipt_number=topup.receipt_number,
        has_receipt=bool(topup.receipt_s3_key),
        created_at=topup.created_at,
    )


def _require_stripe() -> Any:
    svc = get_stripe_service()
    if not svc.configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stripe is not configured",
        )
    return svc


async def _fail_save(db: AsyncSessionDep, topup: Topup, reason: str) -> None:
    """Mark a topup failed and persist the reason."""
    topup.status = TopupStatus.failed
    topup.failure_reason = (reason or "")[:512] or None
    await topup.save(db)


# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------
@router.get("/balance", response_model=BalanceRead)
async def get_balance(owner: BillingManagerDep, db: AsyncSessionDep) -> BalanceRead:
    account = await balance_service.get_or_create_account(db, owner)
    return BalanceRead(
        balance_cents=account.balance_cents,
        default_payment_method_id=account.default_payment_method_id,
        has_payment_method=bool(account.default_payment_method_id),
        min_topup_cents=MIN_TOPUP_CENTS,
        updated_at=account.updated_at,
    )


# ---------------------------------------------------------------------------
# Billing details (the receipt "Bill to" block)
# ---------------------------------------------------------------------------
def _billing_details_read(account: Any, owner: User) -> BillingDetailsRead:
    """Serialize saved billing details, or a profile-based prefill when unsaved."""
    if account.billing_details_saved_at:
        return BillingDetailsRead(
            is_saved=True,
            name=account.billing_name,
            email=account.billing_email,
            phone=account.billing_phone,
            address_line1=account.billing_address_line1,
            address_line2=account.billing_address_line2,
            city=account.billing_city,
            state=account.billing_state,
            postal_code=account.billing_postal_code,
            country=account.billing_country,
        )
    # Unsaved: best-effort prefill so the form opens populated and editable.
    full_name = (
        " ".join(p for p in [owner.first_name, owner.last_name] if p).strip() or None
    )
    return BillingDetailsRead(
        is_saved=False,
        name=full_name,
        email=owner.email,
        country="United States",
    )


@router.get("/billing-details", response_model=BillingDetailsRead)
async def get_billing_details(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> BillingDetailsRead:
    account = await balance_service.get_or_create_account(db, owner)
    return _billing_details_read(account, owner)


@router.put("/billing-details", response_model=BillingDetailsRead)
async def save_billing_details(
    details: BillingDetailsUpdate, owner: BillingManagerDep, db: AsyncSessionDep
) -> BillingDetailsRead:
    """Save/replace the owner's billing details, reused on every receipt."""
    from datetime import UTC, datetime  # noqa: PLC0415

    account = await balance_service.get_or_create_account(db, owner)
    account.billing_name = details.name
    account.billing_email = details.email
    account.billing_phone = details.phone
    account.billing_address_line1 = details.address_line1
    account.billing_address_line2 = details.address_line2
    account.billing_city = details.city
    account.billing_state = details.state
    account.billing_postal_code = details.postal_code
    account.billing_country = details.country
    account.billing_details_saved_at = datetime.now(UTC)
    await account.save(db)
    return _billing_details_read(account, owner)


# ---------------------------------------------------------------------------
# Auto top-up configuration
# ---------------------------------------------------------------------------
def _auto_topup_read(account: Any) -> AutoTopupRead:
    is_active = bool(
        account.auto_topup_enabled
        and account.auto_topup_payment_method_id
        and account.auto_topup_threshold_cents is not None
        and account.auto_topup_amount_cents
        and account.auto_topup_amount_cents >= MIN_TOPUP_CENTS
    )
    return AutoTopupRead(
        enabled=account.auto_topup_enabled,
        is_active=is_active,
        threshold_cents=account.auto_topup_threshold_cents,
        amount_cents=account.auto_topup_amount_cents,
        payment_method_id=account.auto_topup_payment_method_id,
        last_attempt_at=account.auto_topup_last_attempt_at,
        last_error=account.auto_topup_last_error,
        min_topup_cents=MIN_TOPUP_CENTS,
    )


@router.get("/auto-topup", response_model=AutoTopupRead)
async def get_auto_topup(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> AutoTopupRead:
    account = await balance_service.get_or_create_account(db, owner)
    return _auto_topup_read(account)


@router.put("/auto-topup", response_model=AutoTopupRead)
async def save_auto_topup(
    payload: AutoTopupUpdate, owner: BillingManagerDep, db: AsyncSessionDep
) -> AutoTopupRead:
    """Save the owner's auto top-up rule.

    When enabling, the threshold, amount, and a saved card are all required and
    the card is verified against the customer's saved methods.  Saving always
    clears the retry throttle + last error so a corrected rule can fire on the
    next screening instead of waiting out the cooldown.
    """
    account = await balance_service.get_or_create_account(db, owner)

    if payload.enabled:
        if payload.amount_cents is None or payload.amount_cents < MIN_TOPUP_CENTS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Auto top-up amount must be at least "
                f"${MIN_TOPUP_CENTS / 100:,.2f}",
            )
        if payload.threshold_cents is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Set the balance threshold that triggers auto top-up",
            )
        if not payload.payment_method_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Choose a saved card for auto top-up",
            )
        # The card must be one of the customer's saved payment methods (a
        # detached card can't be charged off-session later).
        if account.stripe_customer_id:
            svc = _require_stripe()
            methods = await asyncio.to_thread(
                svc.list_payment_methods, account.stripe_customer_id
            )
            if payload.payment_method_id not in {m["id"] for m in methods}:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="That card is no longer saved. Choose another.",
                )

    account.auto_topup_enabled = payload.enabled
    account.auto_topup_threshold_cents = payload.threshold_cents
    account.auto_topup_amount_cents = payload.amount_cents
    account.auto_topup_payment_method_id = payload.payment_method_id
    account.auto_topup_last_attempt_at = None
    account.auto_topup_last_error = None
    await account.save(db)
    return _auto_topup_read(account)


# ---------------------------------------------------------------------------
# Saved cards (Stripe PaymentMethods)
# ---------------------------------------------------------------------------
@router.get("/payment-methods", response_model=list[PaymentMethodRead])
async def list_payment_methods(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> list[PaymentMethodRead]:
    account = await balance_service.get_or_create_account(db, owner)
    if not account.stripe_customer_id:
        return []
    svc = _require_stripe()
    methods = await asyncio.to_thread(
        svc.list_payment_methods, account.stripe_customer_id
    )
    return [
        PaymentMethodRead(
            **pm, is_default=pm["id"] == account.default_payment_method_id
        )
        for pm in methods
    ]


@router.delete(
    "/payment-methods/{payment_method_id}", status_code=status.HTTP_204_NO_CONTENT
)
async def delete_payment_method(
    payment_method_id: str, owner: BillingManagerDep, db: AsyncSessionDep
) -> None:
    svc = _require_stripe()
    account = await balance_service.get_account(db, owner.id)
    # Verify the card belongs to this owner's customer before detaching — Stripe
    # detaches by global PM id, so without this check any owner could detach
    # another customer's saved card by id.
    if not account or not account.stripe_customer_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Card not found"
        )
    methods = await asyncio.to_thread(
        svc.list_payment_methods, account.stripe_customer_id
    )
    if payment_method_id not in {m["id"] for m in methods}:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Card not found"
        )

    await asyncio.to_thread(svc.detach_payment_method, payment_method_id)
    if account.default_payment_method_id == payment_method_id:
        account.default_payment_method_id = None
        await account.save(db)


# ---------------------------------------------------------------------------
# Topup
# ---------------------------------------------------------------------------
@router.post("/topup", response_model=TopupRead, status_code=status.HTTP_201_CREATED)
async def create_topup(
    topup_in: TopupCreate,
    owner: BillingManagerDep,
    current_user: CurrentUser,
    db: AsyncSessionDep,
) -> TopupRead:
    """Charge a top-up server-side and credit the balance.

    ``payment_method_id`` is a Stripe PaymentMethod — a saved card or a token
    created client-side by Stripe.js (raw card data never reaches us).  The
    PaymentIntent is confirmed immediately; on success the balance is credited
    and a receipt emailed inline.  When ``save_card`` is set, a freshly-tokenized
    card is attached to the customer for reuse.
    """
    if topup_in.amount_cents < MIN_TOPUP_CENTS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Minimum top-up is ${MIN_TOPUP_CENTS / 100:,.2f}",
        )

    svc = _require_stripe()
    account = await balance_service.get_or_create_account(db, owner)
    if not account.stripe_customer_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not create a Stripe customer",
        )

    payment_method_id = topup_in.payment_method_id
    topup = Topup(
        user_id=owner.id,
        amount_cents=topup_in.amount_cents,
        status=TopupStatus.pending,
        stripe_payment_method_id=payment_method_id,
        # Record who actually initiated the charge — the owner, or a delegated
        # Admin + Billing Manager acting on the owner's account.
        created_by=current_user.id,
    )
    topup = await topup.save(db)
    metadata = {"topup_id": str(topup.id), "user_id": str(owner.id)}

    try:
        # Capture card metadata for the receipt.
        pm = await asyncio.to_thread(svc.get_payment_method, payment_method_id)
        topup.card_brand, topup.card_last4 = pm.get("brand"), pm.get("last4")

        intent = await asyncio.to_thread(
            lambda: svc.create_payment_intent(
                customer_id=account.stripe_customer_id,
                amount_cents=topup_in.amount_cents,
                payment_method_id=payment_method_id,
                metadata=metadata,
                off_session=False,
                setup_future_usage="off_session" if topup_in.save_card else None,
            )
        )
    except stripe.CardError as exc:
        await _fail_save(db, topup, exc.user_message or str(exc))
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=exc.user_message or "Your card was declined",
        ) from exc
    except (stripe.StripeError, StripeNotConfigured) as exc:
        await _fail_save(db, topup, str(exc))
        logger.exception("topup_charge_failed", topup_id=topup.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment processing failed",
        ) from exc

    topup.stripe_payment_intent_id = intent.id
    await topup.save(db)

    if intent.status == "succeeded":
        if topup_in.save_card:
            account.default_payment_method_id = payment_method_id
            await account.save(db)
        await billing_service.finalize_topup_succeeded(db, intent.id)
        await db.refresh(topup)
        return _to_topup_read(topup)

    # 3-D Secure (requires_action) needs client-side confirmation we don't do
    # here; treat any non-succeeded status as a failure with a clear message.
    await _fail_save(
        db,
        topup,
        "This card requires additional authentication. Please try another card.",
    )
    raise HTTPException(
        status_code=status.HTTP_402_PAYMENT_REQUIRED,
        detail=topup.failure_reason,
    )


# ---------------------------------------------------------------------------
# History (paginated)
# ---------------------------------------------------------------------------
@router.get("/topups", response_model=FleetPage[TopupRead])
async def list_topups(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
) -> Any:
    stmt = select(Topup).where(Topup.user_id == owner.id)
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Topup.created_at,
            "amount_cents": Topup.amount_cents,
            "status": Topup.status,
        },
        default_column=Topup.created_at,
    )
    return await paginate(
        db,
        stmt,
        transformer=lambda items: [_to_topup_read(t) for t in items],
    )


@router.get("/ledger", response_model=FleetPage[LedgerEntryRead])
async def list_ledger(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    sort: SortParams = Depends(),
) -> Any:
    # Outer-join the carrier so its name comes back in the same query (no N+1)
    # and can be used as a sort key. carrier_name is NULL for direct topups /
    # carrier-less entries.
    stmt = (
        select(LedgerEntry, Carrier.name)
        .outerjoin(Carrier, Carrier.id == LedgerEntry.carrier_id)
        .where(LedgerEntry.user_id == owner.id)
    )
    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": LedgerEntry.created_at,
            "amount_cents": LedgerEntry.amount_cents,
            "carrier_name": Carrier.name,
        },
        default_column=LedgerEntry.created_at,
    )

    def _to_read(entry: LedgerEntry, carrier_name: str | None) -> LedgerEntryRead:
        read = LedgerEntryRead.model_validate(entry, from_attributes=True)
        read.carrier_name = carrier_name
        return read

    # The 2-column select makes paginate yield (LedgerEntry, name) rows; the
    # transformer just merges each pair into the response schema.
    return await paginate(
        db,
        stmt,
        transformer=lambda rows: [_to_read(entry, name) for entry, name in rows],
    )


@router.get("/topups/{topup_id}/receipt", response_model=ReceiptUrlRead)
async def get_topup_receipt(
    topup_id: int, owner: BillingManagerDep, db: AsyncSessionDep
) -> ReceiptUrlRead:
    topup = await Topup.find(db, topup_id)
    if topup is None or topup.user_id != owner.id:
        raise HTTPException(status_code=404, detail="Topup not found")
    if topup.status != TopupStatus.succeeded:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Receipt is only available for successful top-ups",
        )

    # Generate + store the receipt on demand if the background worker hasn't yet
    # (idempotent — returns the existing key when one is already stored).
    s3_key = await billing_service.ensure_receipt_stored(db, topup)
    if not s3_key:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not generate the receipt. Please try again shortly.",
        )

    url = get_s3_service().get_presigned_download_url(
        object_name=s3_key,
        filename=f"{topup.receipt_number or f'topup-{topup.id}'}.pdf",
    )
    if not url:
        raise HTTPException(status_code=500, detail="Could not generate download URL")
    return ReceiptUrlRead(url=url)
