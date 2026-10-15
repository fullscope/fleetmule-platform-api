"""Carrier-owner prepaid balance, saved cards, topups, and ledger.

Mounted globally at ``/api/v1/users/me/billing`` (not nested under a carrier):
the balance belongs to the carrier-owner *user*, and any MVR/PSP run in any of
their carriers debits it.  Access is gated by :func:`require_billing_manager`
(the owner, or a member holding both the Admin and Billing Manager roles).

The two history endpoints (``/topups``, ``/ledger``) take an optional
``start``/``end`` period and each has a matching ``/export`` that downloads the
**whole** filtered period as CSV, XLSX, or a branded PDF statement.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Any, Literal, NamedTuple

import stripe
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.integrations.stripe import StripeNotConfigured, get_stripe_service
from fleetmule_core.models.billing import LedgerEntry, Topup, TopupStatus
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service
from sqlalchemy import case, func
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.core.billing_constants import MIN_TOPUP_CENTS, TOPUP_IN_FLIGHT_SECONDS
from src.deps.rbac import list_billing_accounts, require_billing_manager
from src.schemas.billing import (
    AutoTopupRead,
    AutoTopupUpdate,
    BalanceRead,
    BillingAccountCarrierRead,
    BillingAccountRead,
    BillingDetailsRead,
    BillingDetailsUpdate,
    LedgerEntryRead,
    PaymentMethodRead,
    ReceiptUrlRead,
    TopupCreate,
    TopupRead,
)
from src.services import billing_export, billing_service
from src.utils.filenames import sanitize_filename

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
# Accounts (which billing account is this surface showing?)
# ---------------------------------------------------------------------------
@router.get("/accounts", response_model=list[BillingAccountRead])
async def list_accounts(
    current_user: CurrentUser, db: AsyncSessionDep
) -> list[BillingAccountRead]:
    """List the billing accounts the caller may act on.

    Not gated by :func:`require_billing_manager`: a caller with no billing
    authority gets an empty list rather than a 403, so the UI can ask this
    question without having to guess the answer first.  Every other endpoint
    here takes the chosen ``owner_id`` from this list as a query param; the
    first entry is the one they resolve to when it is omitted.
    """
    accounts = await list_billing_accounts(db, current_user)
    return [
        BillingAccountRead(
            owner_id=a.owner.id,
            owner_name=(
                " ".join(
                    part for part in (a.owner.first_name, a.owner.last_name) if part
                ).strip()
                or a.owner.email
            ),
            owner_email=a.owner.email,
            is_self=a.is_self,
            carriers=[
                BillingAccountCarrierRead(carrier_id=c.id, carrier_name=c.name)
                for c in a.carriers
            ],
        )
        for a in accounts
    ]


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
def _billing_details_read(account: Any | None, owner: User) -> BillingDetailsRead:
    """Serialize saved billing details, or a profile-based prefill when unsaved.

    *account* may be ``None``: a read-only caller (a statement download) looks the
    account up without creating one, and an owner who has never topped up has no
    row yet.  That is the same "unsaved" case as a row with no details on it.
    """
    if account is not None and account.billing_details_saved_at:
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
    changed = False
    if account.default_payment_method_id == payment_method_id:
        account.default_payment_method_id = None
        changed = True
    if account.auto_topup_payment_method_id == payment_method_id:
        # A detached card cannot be charged. Left as it was, auto top-up kept
        # reading as on and active, and every attempt failed where nobody saw.
        # Turn it off and say why on the settings card.
        account.auto_topup_payment_method_id = None
        if account.auto_topup_enabled:
            account.auto_topup_enabled = False
            account.auto_topup_last_error = billing_service.AUTO_TOPUP_CARD_REMOVED
        changed = True
    if changed:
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

    # An earlier top-up whose outcome we never learned (the request died, or
    # lost its connection to Stripe) is settled from Stripe's record before the
    # card is charged again. If that payment did go through, the owner already
    # has the money they are about to pay for a second time.
    earlier = await billing_service.reconcile_pending_topups(db, user_id=owner.id)
    if earlier["settled"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "An earlier top-up has now been confirmed and added to the "
                "balance. Check the balance before paying again."
            ),
        )
    if earlier["error"]:
        # We could not find out whether the earlier payment went through, so
        # charging again now risks taking the money twice.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "We could not check the status of an earlier top-up. "
                "Please try again in a few minutes."
            ),
        )

    # One top-up at a time per account.  A second request that arrives while
    # the first is still at Stripe — a double click, or the owner and a billing
    # manager paying at once — would charge the card again, so it is refused.
    # The check and the insert of this request's own ``pending`` row happen
    # under the account lock: the request behind us waits here, then finds our
    # row.  (``save`` commits, which releases the lock.)
    payment_method_id = topup_in.payment_method_id
    account = await balance_service.lock_account(db, owner.id) or account
    in_flight = (
        await db.exec(
            select(Topup.id)
            .where(
                Topup.user_id == owner.id,
                Topup.status == TopupStatus.pending,
                Topup.is_auto.is_(False),
                Topup.created_at
                >= datetime.now(UTC) - timedelta(seconds=TOPUP_IN_FLIGHT_SECONDS),
            )
            .limit(1)
        )
    ).first()
    if in_flight is not None:
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "A top-up for this account is already being processed. "
                "Check the balance before trying again."
            ),
        )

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
                idempotency_key=billing_service.topup_idempotency_key(topup),
            )
        )
    except stripe.CardError as exc:
        await _fail_save(db, topup, exc.user_message or str(exc))
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=exc.user_message or "Your card was declined",
        ) from exc
    except billing_service.CHARGE_OUTCOME_UNKNOWN as exc:
        # The connection failed after the request may have reached Stripe, so
        # the card may have been charged. The top-up stays pending: it blocks an
        # immediate second attempt, and reconciliation credits it or marks it
        # failed from what Stripe recorded.
        logger.warning("topup_charge_outcome_unknown", topup_id=topup.id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "We could not confirm this payment. If your card was charged, "
                "the balance will update within a few minutes. Please check it "
                "before trying again."
            ),
        ) from exc
    except (stripe.StripeError, StripeNotConfigured) as exc:
        await _fail_save(db, topup, str(exc))
        logger.exception("topup_charge_failed", topup_id=topup.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment processing failed",
        ) from exc

    # From here the card may have been charged. The id is saved first so that,
    # whatever happens next, the top-up points at its PaymentIntent.
    topup.stripe_payment_intent_id = intent.id
    await topup.save(db)

    if intent.status == "succeeded":
        if topup_in.save_card:
            account.default_payment_method_id = payment_method_id
            await account.save(db)
        await billing_service.finalize_topup(db, topup.id, intent.id)
        await db.refresh(topup)
        return _to_topup_read(topup)

    if intent.status == "processing":
        # Not a failure: Stripe has the payment and will finish it. Leave the
        # top-up pending for reconciliation to credit once it succeeds.
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "Your payment is still being processed. The balance will update "
                "once it is confirmed. Please check it before trying again."
            ),
        )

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
# History (paginated + period filter + exports)
# ---------------------------------------------------------------------------
# Period bounds shared by the list + export endpoints.  Both are optional dates
# (omit one for an open-ended range, both for all time) and both are inclusive:
# the end date resolves to the *end* of that day, so a "Jun 1 – Jun 30" period
# keeps Jun 30's entries instead of cutting them off at midnight.


class Period(NamedTuple):
    """A resolved history window as UTC instants; either side may be None."""

    start: datetime | None
    end: datetime | None


def period_params(
    start: Annotated[
        date | None,
        Query(description="Only include entries created on/after this date (UTC)."),
    ] = None,
    end: Annotated[
        date | None,
        Query(description="Only include entries created on/before this date (UTC)."),
    ] = None,
) -> Period:
    """Resolve the period query params, rejecting an inverted range."""
    if start and end and start > end:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start must be on or before end",
        )
    return Period(
        datetime.combine(start, time.min, UTC) if start else None,
        datetime.combine(end, time.max, UTC) if end else None,
    )


PeriodDep = Annotated[Period, Depends(period_params)]

# A spreadsheet export streams the whole period, so it needs a ceiling to stop
# one request materializing an unbounded result set in memory.  Unlike the PDF
# — a document, which truncates with a visible note on the page — a spreadsheet
# has nowhere to say "there was more", and a short financial export that looks
# complete is worse than none: over this many rows the download is refused (413)
# and the owner narrows the period.
_EXPORT_MAX_ROWS = 50_000


def _apply_period(stmt: Any, column: Any, period: Period):
    """Constrain *stmt* to the period window on *column* (both ends inclusive)."""
    if period.start is not None:
        stmt = stmt.where(column >= period.start)
    if period.end is not None:
        stmt = stmt.where(column <= period.end)
    return stmt


def _too_many_rows(cap: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        detail=(
            f"This period has more than {cap:,} entries, which is too many for a "
            "single spreadsheet. Narrow the period and export again."
        ),
    )


def _export_response(
    payload: bytes, export_format: str, stem: str, period: str
) -> Response:
    """Wrap rendered export bytes in an attachment response."""
    slug = re.sub(r"[^a-z0-9]+", "-", period.lower()).strip("-")
    filename = sanitize_filename(f"{stem}_{slug}.{export_format}")
    return Response(
        content=payload,
        media_type=billing_export.MEDIA_TYPES[export_format],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _account_lines(owner: User, account: Any | None) -> list[str]:
    """The "Account" block of a statement PDF (saved billing details, or profile)."""
    details = _billing_details_read(account, owner)
    city_line = ", ".join(p for p in [details.city, details.state] if p)
    if details.postal_code:
        city_line = f"{city_line} {details.postal_code}".strip()
    return [
        line
        for line in (
            details.name,
            details.address_line1,
            details.address_line2,
            city_line,
            details.country,
            details.email,
        )
        if line
    ]


@router.get("/topups", response_model=FleetPage[TopupRead])
async def list_topups(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    period: PeriodDep,
    sort: SortParams = Depends(),
) -> Any:
    stmt = _apply_period(
        select(Topup).where(Topup.user_id == owner.id), Topup.created_at, period
    )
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
    period: PeriodDep,
    sort: SortParams = Depends(),
) -> Any:
    # Outer-join the carrier so its name comes back in the same query (no N+1)
    # and can be used as a sort key. carrier_name is NULL for direct topups /
    # carrier-less entries.
    stmt = _apply_period(
        select(LedgerEntry, Carrier.name)
        .outerjoin(Carrier, Carrier.id == LedgerEntry.carrier_id)
        .where(LedgerEntry.user_id == owner.id),
        LedgerEntry.created_at,
        period,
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


# ---------------------------------------------------------------------------
# Exports (CSV / XLSX / PDF over the same period filter)
# ---------------------------------------------------------------------------
_TOPUP_COLUMNS = [
    billing_export.ExportColumn("created_at", "Date", "datetime"),
    billing_export.ExportColumn("amount_cents", "Amount", "money"),
    billing_export.ExportColumn("status", "Status"),
    billing_export.ExportColumn("source", "Source"),
    billing_export.ExportColumn("card", "Card"),
    billing_export.ExportColumn("receipt_number", "Receipt #"),
]

# The three text columns are very unevenly sized on this table — a Type is one
# short label, a Description carries a screening kind plus a full driver name —
# so they declare PDF widths rather than splitting the row evenly.  Weights are
# relative; the values below leave Type wide enough for "Clearinghouse" and
# Carrier wide enough for a typical company name on one line.
_LEDGER_COLUMNS = [
    billing_export.ExportColumn("created_at", "Date", "datetime"),
    billing_export.ExportColumn("entry_type", "Type", width=1.3),
    billing_export.ExportColumn("carrier_name", "Carrier", width=2.6),
    billing_export.ExportColumn("description", "Description", width=3.6),
    billing_export.ExportColumn("amount_cents", "Amount", "money"),
    billing_export.ExportColumn("balance_after_cents", "Balance", "money"),
]

_LEDGER_TYPE_LABELS = {
    "topup": "Top-up",
    "mvr": "MVR",
    "psp": "PSP",
    "clearinghouse": "Clearinghouse",
    "adjustment": "Adjustment",
    "refund": "Refund",
}


async def _render_export(
    *,
    export_format: str,
    columns: list[billing_export.ExportColumn],
    rows: list[dict[str, Any]],
    truncated: bool,
    title: str,
    stem: str,
    owner: User,
    account: Any | None,
    period: Period,
    extra_meta: list[tuple[str, str]],
) -> Response:
    """Render *rows* in the requested format and wrap them in a download."""
    label = billing_export.period_label(period.start, period.end)
    if export_format == "csv":
        payload = billing_export.build_csv(columns, rows)
    elif export_format == "xlsx":
        payload = billing_export.build_xlsx(columns, rows, sheet_name=title)
    else:
        payload = await billing_export.build_pdf(
            columns,
            rows,
            title=title,
            account_lines=_account_lines(owner, account),
            meta=[("Period", label), *extra_meta],
            truncated=truncated,
        )
    logger.info(
        "billing_export_downloaded",
        user_id=owner.id,
        export=stem,
        format=export_format,
        rows=len(rows),
        truncated=truncated,
    )
    return _export_response(payload, export_format, stem, label)


@router.get("/topups/export")
async def export_topups(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    period: PeriodDep,
    export_format: Literal["csv", "xlsx", "pdf"] = Query(default="csv", alias="format"),
) -> Response:
    """Download the owner's top-up history for a period as CSV, XLSX, or PDF.

    Covers the whole period, not just the page shown in the table.  The PDF is a
    statement and truncates at ``billing_export.PDF_MAX_ROWS`` with a note saying
    so; a spreadsheet over ``_EXPORT_MAX_ROWS`` is refused with a 413 rather than
    silently handing back a short file.
    """
    cap = billing_export.PDF_MAX_ROWS if export_format == "pdf" else _EXPORT_MAX_ROWS
    stmt = _apply_period(
        select(Topup).where(Topup.user_id == owner.id), Topup.created_at, period
    ).order_by(Topup.created_at.desc(), Topup.id.desc())
    topups = (await db.exec(stmt.limit(cap + 1))).all()
    truncated = len(topups) > cap
    if truncated and export_format != "pdf":
        raise _too_many_rows(cap)
    topups = topups[:cap]

    rows = [
        {
            "created_at": topup.created_at,
            "amount_cents": topup.amount_cents,
            # e.g. requires_action -> "Requires Action", not "Requires_Action".
            "status": str(topup.status).replace("_", " ").title(),
            "source": "Auto top-up" if topup.is_auto else "Manual",
            "card": (
                f"{(topup.card_brand or 'Card').title()} ****{topup.card_last4}"
                if topup.card_last4
                else ""
            ),
            "receipt_number": topup.receipt_number,
        }
        for topup in topups
    ]

    account = None
    extra_meta: list[tuple[str, str]] = []
    if export_format == "pdf":
        # The statement's figures describe the *period*, so they are aggregated in
        # SQL over the whole window — summing the Python list would under-report a
        # truncated statement's own totals.
        entries, succeeded = (
            await db.exec(
                _apply_period(
                    select(
                        func.count(Topup.id),
                        func.coalesce(
                            func.sum(
                                case(
                                    (
                                        Topup.status == TopupStatus.succeeded,
                                        Topup.amount_cents,
                                    ),
                                    else_=0,
                                )
                            ),
                            0,
                        ),
                    ).where(Topup.user_id == owner.id),
                    Topup.created_at,
                    period,
                )
            )
        ).one()
        # Read-only: a download must never create billing state (nor call Stripe).
        account = await balance_service.get_account(db, owner.id)
        extra_meta = [
            ("Entries", f"{entries:,}"),
            ("Total topped up", f"${succeeded / 100:,.2f}"),
        ]

    return await _render_export(
        export_format=export_format,
        columns=_TOPUP_COLUMNS,
        rows=rows,
        truncated=truncated,
        title="Top-up history",
        stem="fleetmule_topups",
        owner=owner,
        account=account,
        period=period,
        extra_meta=extra_meta,
    )


async def _closing_balance_cents(
    db: AsyncSessionDep, user_id: int, end: datetime | None
) -> int:
    """The balance at the *end of the period* — not the balance right now.

    A statement headed "Jun 1 – Jun 30" has to close on Jun 30's balance.  The
    ledger is append-only and each row carries the balance it produced, so the
    closing figure is ``balance_after_cents`` on the last entry at/before the
    period end (0 for an owner with no entries by then).  Deliberately ignores
    the period *start*: a window's closing balance is a running total, not the
    sum of the window.
    """
    stmt = (
        select(LedgerEntry.balance_after_cents)
        .where(LedgerEntry.user_id == user_id)
        .order_by(LedgerEntry.created_at.desc(), LedgerEntry.id.desc())
        .limit(1)
    )
    if end is not None:
        stmt = stmt.where(LedgerEntry.created_at <= end)
    return (await db.exec(stmt)).first() or 0


@router.get("/ledger/export")
async def export_ledger(
    owner: BillingManagerDep,
    db: AsyncSessionDep,
    period: PeriodDep,
    export_format: Literal["csv", "xlsx", "pdf"] = Query(default="csv", alias="format"),
) -> Response:
    """Download the owner's balance ledger for a period as CSV, XLSX, or PDF.

    Same contract as :func:`export_topups`: the PDF statement truncates with a
    note, a spreadsheet over ``_EXPORT_MAX_ROWS`` is refused with a 413.
    """
    cap = billing_export.PDF_MAX_ROWS if export_format == "pdf" else _EXPORT_MAX_ROWS
    stmt = _apply_period(
        select(LedgerEntry, Carrier.name)
        .outerjoin(Carrier, Carrier.id == LedgerEntry.carrier_id)
        .where(LedgerEntry.user_id == owner.id),
        LedgerEntry.created_at,
        period,
    ).order_by(LedgerEntry.created_at.desc(), LedgerEntry.id.desc())
    entries = (await db.exec(stmt.limit(cap + 1))).all()
    truncated = len(entries) > cap
    if truncated and export_format != "pdf":
        raise _too_many_rows(cap)
    entries = entries[:cap]

    rows = [
        {
            "created_at": entry.created_at,
            "entry_type": _LEDGER_TYPE_LABELS.get(
                str(entry.entry_type), str(entry.entry_type)
            ),
            "carrier_name": carrier_name or "",
            "description": entry.description,
            "amount_cents": entry.amount_cents,
            "balance_after_cents": entry.balance_after_cents,
        }
        for entry, carrier_name in entries
    ]

    account = None
    extra_meta: list[tuple[str, str]] = []
    if export_format == "pdf":
        # Aggregated over the whole period in SQL, not over `entries` — a
        # truncated statement must not under-report its own totals.
        count, charged, credited = (
            await db.exec(
                _apply_period(
                    select(
                        func.count(LedgerEntry.id),
                        func.coalesce(
                            func.sum(
                                case(
                                    (
                                        LedgerEntry.amount_cents < 0,
                                        -LedgerEntry.amount_cents,
                                    ),
                                    else_=0,
                                )
                            ),
                            0,
                        ),
                        func.coalesce(
                            func.sum(
                                case(
                                    (
                                        LedgerEntry.amount_cents > 0,
                                        LedgerEntry.amount_cents,
                                    ),
                                    else_=0,
                                )
                            ),
                            0,
                        ),
                    ).where(LedgerEntry.user_id == owner.id),
                    LedgerEntry.created_at,
                    period,
                )
            )
        ).one()
        closing = await _closing_balance_cents(db, owner.id, period.end)
        # Read-only: a download must never create billing state (nor call Stripe).
        account = await balance_service.get_account(db, owner.id)
        extra_meta = [
            ("Entries", f"{count:,}"),
            ("Charges", f"${charged / 100:,.2f}"),
            ("Credits", f"${credited / 100:,.2f}"),
            ("Closing balance", f"${closing / 100:,.2f}"),
        ]

    return await _render_export(
        export_format=export_format,
        columns=_LEDGER_COLUMNS,
        rows=rows,
        truncated=truncated,
        title="Balance ledger",
        stem="fleetmule_ledger",
        owner=owner,
        account=account,
        period=period,
        extra_meta=extra_meta,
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
