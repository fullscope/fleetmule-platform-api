"""API-side billing orchestration for a succeeded top-up.

Keeps the "a payment succeeded" transition in one idempotent place: the topup
endpoint calls :func:`finalize_topup_succeeded` after Stripe confirms the
PaymentIntent (credit the balance once, then hand receipt PDF/S3/email off to a
Celery task).  The receipt PDF/S3 build is also exposed via
:func:`ensure_receipt_stored` so the download endpoint can produce it on demand
if the user clicks before the worker has finished.
"""

from __future__ import annotations

import asyncio
import html
from datetime import UTC, datetime, timedelta

import stripe
import structlog
from fleetmule_core.integrations.email import get_email_service
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.integrations.stripe import StripeNotConfigured, get_stripe_service
from fleetmule_core.models.billing import (
    Topup,
    TopupStatus,
    UserBillingAccount,
)
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service, receipt_service
from fleetmule_core.services.email_templates import (
    Cta,
    render_branded_email,
    sanitize_display_name,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.billing_constants import (
    AUTO_TOPUP_COOLDOWN_SECONDS,
    TOPUP_IN_FLIGHT_SECONDS,
    TOPUP_UNCONFIRMED_GIVE_UP_SECONDS,
)

logger = structlog.get_logger()

# Stripe errors that leave the outcome of a charge unknown: the request may
# have reached Stripe and been carried out before the connection failed. A
# top-up that ends this way is left ``pending`` for the reconciliation sweep to
# settle from Stripe's record — calling it failed would invite a second charge.
CHARGE_OUTCOME_UNKNOWN = (stripe.APIConnectionError, stripe.APIError)


def topup_idempotency_key(topup: Topup) -> str:
    """The Stripe idempotency key for *topup*'s one charge.

    Stable for the row, so the same top-up sent twice is charged once.  The
    creation time is part of it because row ids start again on a fresh database
    while Stripe remembers a key for a day: a bare ``topup-1`` from a reset
    test environment would be refused as a reused key with different amounts.
    """
    created = topup.created_at
    stamp = int(created.timestamp()) if created is not None else 0
    return f"topup-{topup.id}-{stamp}"


async def _find_topup_by_intent(
    db: AsyncSession, payment_intent_id: str
) -> Topup | None:
    result = await db.exec(
        select(Topup).where(Topup.stripe_payment_intent_id == payment_intent_id)
    )
    return result.first()


def _receipt_email_html(topup: Topup, receipt_number: str) -> str:
    amount = f"${topup.amount_cents / 100:,.2f}"
    safe_amount = html.escape(amount)
    safe_receipt_number = html.escape(receipt_number)
    return (
        f"<p>Thanks for your payment.</p>"
        f"<p>Your balance top-up of <strong>{safe_amount}</strong> was successful. "
        f"Your receipt (<strong>{safe_receipt_number}</strong>) is attached as a PDF "
        f"and is also available to download from your account billing history.</p>"
    )


async def _store_receipt_pdf(
    db: AsyncSession, topup: Topup, user: User
) -> tuple[str, bytes] | None:
    """Build the receipt PDF, upload it to S3, and persist ``receipt_s3_key``.

    Returns ``(s3_key, pdf_bytes)`` on success or ``None`` if the PDF couldn't be
    built or stored.  Best-effort: failures are logged, never raised.
    """
    # Build the PDF (blocking — run off the event loop).  The owner's saved
    # billing details fill the receipt's "Bill to" block.
    account = await balance_service.get_account(db, user.id)
    try:
        pdf_bytes = await asyncio.to_thread(
            receipt_service.build_receipt_pdf, topup, user, account
        )
    except Exception:
        logger.exception("topup_receipt_pdf_failed", topup_id=topup.id)
        return None

    s3_key = f"users/{user.id}/receipts/topup_{topup.id}.pdf"
    try:
        uploaded = await asyncio.to_thread(
            get_s3_service().upload_file, pdf_bytes, s3_key, "application/pdf"
        )
    except Exception:
        logger.exception("topup_receipt_s3_error", topup_id=topup.id)
        uploaded = False
    if not uploaded:
        logger.error("topup_receipt_s3_upload_failed", topup_id=topup.id)
        return None

    if not topup.receipt_number:
        topup.receipt_number = receipt_service.generate_receipt_number(topup)
    topup.receipt_s3_key = s3_key
    await topup.save(db)
    return s3_key, pdf_bytes


async def ensure_receipt_stored(db: AsyncSession, topup: Topup) -> str | None:
    """Return the S3 key for the receipt PDF, generating it on demand if absent.

    Used by the download endpoint so a receipt is always retrievable even when
    the background email task hasn't produced it yet.  Idempotent: returns the
    existing key untouched if one is already stored.
    """
    if topup.receipt_s3_key:
        return topup.receipt_s3_key

    user = await User.find(db, topup.user_id)
    if user is None:
        logger.warning("topup_receipt_user_missing", topup_id=topup.id)
        return None

    stored = await _store_receipt_pdf(db, topup, user)
    return stored[0] if stored else None


async def generate_and_deliver_receipt(db: AsyncSession, topup: Topup) -> None:
    """Build the receipt PDF, store it in S3, and email it to the user.

    Invoked by the Celery task once a top-up succeeds.  Best-effort: S3/email
    failures are logged but never raised, so a delivery hiccup can't undo a
    credited balance.
    """
    user = await User.find(db, topup.user_id)
    if user is None or not user.email:
        logger.warning("topup_receipt_user_missing", topup_id=topup.id)
        return

    # Build + store the PDF (reuses an already-stored receipt if present).
    if topup.receipt_s3_key:
        account = await balance_service.get_account(db, user.id)
        try:
            pdf_bytes = await asyncio.to_thread(
                receipt_service.build_receipt_pdf, topup, user, account
            )
        except Exception:
            logger.exception("topup_receipt_pdf_failed", topup_id=topup.id)
            return
    else:
        stored = await _store_receipt_pdf(db, topup, user)
        if stored is None:
            return
        _, pdf_bytes = stored

    receipt_number = topup.receipt_number or receipt_service.generate_receipt_number(
        topup
    )

    # Email it to everyone who can manage the owner's billing — the owner, while
    # active, plus any delegated manager (Admin + Billing Manager) — so whoever handles
    # payments gets the receipt. Raw bytes; providers handle encoding.
    recipients = await balance_service.billing_manager_users(db, user.id)
    if user.is_active and all(r.id != user.id for r in recipients):
        recipients.append(user)

    email_service = get_email_service()
    subject = f"Your Fleetmule receipt {receipt_number}"
    body_html = _receipt_email_html(topup, receipt_number)
    rendered = render_branded_email(title=subject, body_html=body_html)
    from_email = email_service.get_inbox("notifications")
    attachments = [{"filename": f"{receipt_number}.pdf", "content": pdf_bytes}]

    sent_any = False
    for recipient in recipients:
        if not recipient.email:
            continue
        try:
            await asyncio.to_thread(
                email_service._send_email_raw,
                to=recipient.email,
                subject=subject,
                html=rendered.html,
                text=rendered.text,
                from_email=from_email,
                attachments=attachments,
                # Per-recipient key so each address is deduped independently.
                idempotency_key=f"topup-receipt-{topup.id}-{recipient.id}",
                # A billing receipt is transactional-critical — never carries
                # List-Unsubscribe headers.
                unsubscribable=False,
            )
            sent_any = True
        except Exception:
            logger.warning(
                "topup_receipt_email_failed",
                topup_id=topup.id,
                recipient_id=recipient.id,
                exc_info=True,
            )

    if sent_any:
        topup.receipt_emailed_at = datetime.now(UTC)
        await topup.save(db)

    logger.info(
        "topup_receipt_delivered", topup_id=topup.id, recipients=len(recipients)
    )


async def finalize_topup_succeeded(
    db: AsyncSession, payment_intent_id: str
) -> Topup | None:
    """Settle the top-up that created *payment_intent_id* (see :func:`finalize_topup`)."""
    topup = await _find_topup_by_intent(db, payment_intent_id)
    if topup is None:
        logger.warning("topup_finalize_unknown_intent", intent=payment_intent_id)
        return None
    return await finalize_topup(db, topup.id, payment_intent_id)


async def finalize_topup(
    db: AsyncSession, topup_id: int, payment_intent_id: str | None = None
) -> Topup | None:
    """Mark a topup succeeded, credit the balance, and email a receipt.

    Idempotent: the status change and the credit are one transaction in core
    (``balance_service.settle_topup``), and a topup already ``succeeded`` is
    returned unchanged, so the request that made the charge and the
    reconciliation sweep can both arrive here without double-crediting.
    """
    topup, entry = await balance_service.settle_topup(
        db, topup_id, payment_intent_id=payment_intent_id
    )
    if topup is None:
        logger.warning("topup_finalize_unknown_topup", topup_id=topup_id)
        return None
    if entry is None:
        return topup  # settled earlier — nothing more to do

    logger.info(
        "topup_succeeded",
        topup_id=topup.id,
        user_id=topup.user_id,
        amount_cents=topup.amount_cents,
    )

    # Re-evaluate delinquency now the balance has been credited — a top-up that
    # clears the negative balance restores the owner to Active immediately.
    try:
        from fleetmule_core.services.billing import (  # noqa: PLC0415
            delinquency_service,
        )

        await delinquency_service.evaluate_for_owner(db, topup.user_id)
    except Exception:
        logger.warning(
            "topup_delinquency_eval_failed", topup_id=topup.id, exc_info=True
        )

    # Hand receipt PDF generation, S3 upload, and email off to a background
    # worker. The download endpoint generates on demand if a user clicks before
    # the worker finishes (see ``ensure_receipt_stored``).
    try:
        from src.workers.tasks.topup_receipt import send_topup_receipt  # noqa: PLC0415

        send_topup_receipt.delay(topup.id)
    except Exception:
        logger.warning("topup_receipt_enqueue_failed", topup_id=topup.id, exc_info=True)

    return topup


# ---------------------------------------------------------------------------
# Reconciliation — top-ups whose outcome we never learned
# ---------------------------------------------------------------------------
async def _fail_topup(db: AsyncSession, topup: Topup, reason: str) -> None:
    """Mark *topup* failed; an auto top-up also shows the reason on its card."""
    clean = (reason or "")[:512] or None
    topup.status = TopupStatus.failed
    topup.failure_reason = clean
    await topup.save(db)
    if topup.is_auto:
        account = await balance_service.get_account(db, topup.user_id)
        if account is not None:
            account.auto_topup_last_error = clean
            await account.save(db)
        await notify_auto_topup_failed(
            db, owner_id=topup.user_id, amount_cents=topup.amount_cents, reason=clean
        )


async def _reconcile_topup(db: AsyncSession, topup: Topup, now: datetime) -> str:
    """Bring one stale ``pending`` top-up in line with what Stripe did.

    Returns what happened: ``settled`` (Stripe took the money — credited now),
    ``failed`` (no charge was made, or it did not complete), or ``waiting``
    (still in progress at Stripe, or too early to give up on).
    """
    svc = get_stripe_service()
    created = topup.created_at or now
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    gave_up = (now - created).total_seconds() >= TOPUP_UNCONFIRMED_GIVE_UP_SECONDS

    if topup.stripe_payment_intent_id:
        intent = await asyncio.to_thread(
            svc.get_payment_intent, topup.stripe_payment_intent_id
        )
    else:
        # The request died before the PaymentIntent id was saved. The charge was
        # stamped with this top-up's id, so look for it on the customer.
        account = await balance_service.get_account(db, topup.user_id)
        intent = None
        if account is not None and account.stripe_customer_id:
            intent = await asyncio.to_thread(
                lambda: svc.find_topup_payment_intent(
                    customer_id=account.stripe_customer_id,
                    topup_id=topup.id,
                    # A margin for clock difference between us and Stripe.
                    created_after=int(created.timestamp()) - 300,
                )
            )

    if intent is None:
        if not gave_up:
            return "waiting"
        await _fail_topup(db, topup, "The payment was not completed.")
        return "failed"

    status = intent.get("status")
    if status == "succeeded":
        if intent.get("amount") != topup.amount_cents:
            # Never credit an amount other than the one Stripe charged for this
            # top-up; leave it for a person to look at.
            logger.error(
                "topup_reconcile_amount_mismatch",
                topup_id=topup.id,
                intent=intent.get("id"),
                charged_cents=intent.get("amount"),
                topup_cents=topup.amount_cents,
            )
            return "waiting"
        await finalize_topup(db, topup.id, intent.get("id"))
        return "settled"
    if status in ("requires_payment_method", "canceled"):
        await _fail_topup(
            db, topup, intent.get("error") or "The payment was not completed."
        )
        return "failed"
    if status == "processing" or not gave_up:
        return "waiting"
    # requires_action / requires_confirmation / requires_capture, long past the
    # point anyone could still complete it.
    await _fail_topup(db, topup, "The payment was not completed.")
    return "failed"


async def reconcile_pending_topups(
    db: AsyncSession,
    *,
    user_id: int | None = None,
    now: datetime | None = None,
    limit: int = 200,
    recover_session: bool = False,
) -> dict[str, int]:
    """Settle or fail top-ups left ``pending`` after their request ended.

    A top-up is confirmed inline by the request that charges the card. When
    that request dies between the charge and the credit, or loses its
    connection to Stripe, the top-up stays ``pending`` and nothing else would
    ever look at it. This asks Stripe what happened to each one older than the
    in-flight window and acts on the answer (see :func:`_reconcile_topup`).

    Run on a schedule for everyone, and for one owner (*user_id*) before they
    are charged again. Returns counts by outcome. An error on one top-up is
    logged and counted, and the rest are still checked.

    *recover_session* is for the sweep, which owns its session: after an error
    it rolls back so one bad row cannot poison the transaction for the others.
    A request must not ask for it — a rollback expires every object the request
    is still holding.
    """
    counts = {"settled": 0, "failed": 0, "waiting": 0, "error": 0}
    if not get_stripe_service().configured:
        return counts

    now = now or datetime.now(UTC)
    stmt = (
        select(Topup.id)
        .where(
            Topup.status == TopupStatus.pending,
            Topup.created_at < now - timedelta(seconds=TOPUP_IN_FLIGHT_SECONDS),
        )
        .order_by(Topup.id)
        .limit(limit)
    )
    if user_id is not None:
        stmt = stmt.where(Topup.user_id == user_id)
    topup_ids = list((await db.exec(stmt)).all())

    for topup_id in topup_ids:
        try:
            topup = await Topup.find(db, topup_id)
            if topup is None or topup.status != TopupStatus.pending:
                continue
            counts[await _reconcile_topup(db, topup, now)] += 1
        except Exception:
            counts["error"] += 1
            logger.warning("topup_reconcile_failed", topup_id=topup_id, exc_info=True)
            if recover_session:
                await db.rollback()

    if topup_ids:
        logger.info("topup_reconcile_complete", user_id=user_id, **counts)
    return counts


# ---------------------------------------------------------------------------
# Auto top-up
# ---------------------------------------------------------------------------
# Shown on the settings card when the card auto top-up charged is removed.
AUTO_TOPUP_CARD_REMOVED = (
    "The card used for auto top-up was removed, so auto top-up has been turned "
    "off. Choose another card to turn it back on."
)


def _auto_topup_failed_email_html(amount_cents: int, reason: str, link: str) -> str:
    safe_amount = html.escape(f"${amount_cents / 100:,.2f}")
    safe_reason = html.escape(reason)
    safe_link = html.escape(link)
    return (
        f"<p>We tried to add <strong>{safe_amount}</strong> to your Fleetmule "
        f"prepaid balance with your saved card, and the charge did not go "
        f"through.</p>"
        f"<p><strong>Reason:</strong> {safe_reason}</p>"
        f"<p>Auto top-up will not try again for a few hours, and your balance "
        f"may go negative in the meantime. "
        f'<a href="{safe_link}">Open billing settings</a> to update the card or '
        f"add funds.</p>"
    )


async def notify_auto_topup_failed(
    db: AsyncSession, *, owner_id: int, amount_cents: int, reason: str | None
) -> int:
    """Email the owner and their billing managers that an auto top-up failed.

    A failed auto top-up used to leave one trace: an error line on the settings
    card.  The balance then ran negative and the first the owner heard of it
    was the delinquency notice.  This tells everyone who can fix the card, at
    most once a day per person (date-stamped idempotency key) since attempts
    repeat every cooldown.  Best-effort: returns the number emailed, never
    raises.
    """
    try:
        owner = await User.find(db, owner_id)
        if owner is None:
            return 0
        recipients = await balance_service.billing_manager_users(db, owner_id)
        if all(r.id != owner_id for r in recipients):
            recipients.append(owner)

        email_service = get_email_service()
        subject = "Action needed: auto top-up could not charge your card"
        link = _low_balance_notify_link()
        rendered = render_branded_email(
            title=subject,
            body_html=_auto_topup_failed_email_html(
                amount_cents, reason or "The payment was not completed.", link
            ),
            cta=Cta(label="Open billing settings", url=link),
        )
        from_email = email_service.get_inbox("notifications")
        today = datetime.now(UTC).date().isoformat()

        notified = 0
        for recipient in recipients:
            if not recipient.email:
                continue
            try:
                await asyncio.to_thread(
                    email_service._send_email_raw,
                    to=recipient.email,
                    subject=subject,
                    html=rendered.html,
                    text=rendered.text,
                    from_email=from_email,
                    idempotency_key=f"auto-topup-failed:{recipient.id}:{today}",
                    # Account-status alert: an opt-out would hide the only
                    # warning before the balance goes negative.
                    unsubscribable=False,
                )
                notified += 1
            except Exception:
                logger.warning(
                    "auto_topup_failed_email_failed",
                    owner_id=owner_id,
                    recipient_id=recipient.id,
                    exc_info=True,
                )
        logger.info("auto_topup_failed_notified", owner_id=owner_id, notified=notified)
        return notified
    except Exception:
        logger.warning(
            "auto_topup_failed_notify_error", owner_id=owner_id, exc_info=True
        )
        return 0


async def _fail_auto_topup(
    db: AsyncSession,
    account: UserBillingAccount,
    topup: Topup,
    reason: str,
) -> None:
    """Mark an auto top-up failed, record the error, and tell the owner.

    The error is surfaced in the billing UI so the owner knows their saved card
    needs attention, and emailed to everyone who manages the account; the
    failed attempt's timestamp (already stamped before the charge) throttles the
    next retry.
    """
    clean = (reason or "")[:512] or None
    topup.status = TopupStatus.failed
    topup.failure_reason = clean
    await topup.save(db)
    account.auto_topup_last_error = clean
    await account.save(db)
    await notify_auto_topup_failed(
        db, owner_id=topup.user_id, amount_cents=topup.amount_cents, reason=clean
    )


def _auto_topup_due(account: UserBillingAccount, now: datetime) -> bool:
    """Whether auto top-up should charge *account* at *now*.

    True only when the rule is on and complete, the balance is at or below the
    threshold, and the last attempt is outside the cooldown.
    """
    if not account.auto_topup_enabled:
        return False
    threshold = account.auto_topup_threshold_cents
    amount = account.auto_topup_amount_cents
    if (
        threshold is None
        or amount is None
        or amount <= 0
        or not account.auto_topup_payment_method_id
        or not account.stripe_customer_id
    ):
        return False
    if account.balance_cents > threshold:
        return False  # still funded — nothing to do
    last = account.auto_topup_last_attempt_at
    if last is not None:
        if last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        if (now - last).total_seconds() < AUTO_TOPUP_COOLDOWN_SECONDS:
            return False
    return True


async def maybe_trigger_auto_topup(
    db: AsyncSession, owner_id: int, *, actor_id: int | None = None
) -> Topup | None:
    """Charge the owner's saved card off-session when auto top-up should fire.

    Fires only when auto top-up is enabled, fully configured, and the current
    balance is at/below the configured threshold.  Throttled by
    ``auto_topup_last_attempt_at`` (see ``AUTO_TOPUP_COOLDOWN_SECONDS``) so a
    repeatedly-declining card isn't re-charged on every screening run.  On
    success the balance is credited via :func:`finalize_topup_succeeded` (which
    also clears delinquency and emails a receipt).

    Best-effort: returns the succeeded :class:`Topup`, or ``None`` when nothing
    was charged (not configured, above threshold, throttled, or the charge
    failed).  Never raises — a billing hiccup must not break the screening that
    triggered it.
    """
    account = await balance_service.get_account(db, owner_id)
    if account is None or not _auto_topup_due(account, datetime.now(UTC)):
        return None

    svc = get_stripe_service()
    if not svc.configured:
        return None

    # Decide again under the account lock, then stamp the attempt (``save``
    # commits and releases the lock).  Two screenings that finish together both
    # get past the check above; the one that arrives second waits here and then
    # reads the first one's stamp, so the saved card is charged once.
    account = await balance_service.lock_account(db, owner_id)
    now = datetime.now(UTC)
    if account is None or not _auto_topup_due(account, now):
        await db.commit()
        return None
    amount = account.auto_topup_amount_cents
    payment_method_id = account.auto_topup_payment_method_id
    account.auto_topup_last_attempt_at = now
    await account.save(db)

    topup = Topup(
        user_id=owner_id,
        amount_cents=amount,
        status=TopupStatus.pending,
        stripe_payment_method_id=payment_method_id,
        is_auto=True,
        created_by=actor_id,
    )
    topup = await topup.save(db)
    metadata = {"topup_id": str(topup.id), "user_id": str(owner_id), "auto": "true"}

    try:
        pm = await asyncio.to_thread(svc.get_payment_method, payment_method_id)
        topup.card_brand, topup.card_last4 = pm.get("brand"), pm.get("last4")
        intent = await asyncio.to_thread(
            lambda: svc.create_payment_intent(
                customer_id=account.stripe_customer_id,
                amount_cents=amount,
                payment_method_id=payment_method_id,
                metadata=metadata,
                off_session=True,
                idempotency_key=topup_idempotency_key(topup),
            )
        )
    except stripe.CardError as exc:
        await _fail_auto_topup(db, account, topup, exc.user_message or str(exc))
        logger.info("auto_topup_card_declined", topup_id=topup.id, user_id=owner_id)
        return None
    except CHARGE_OUTCOME_UNKNOWN:
        # Stripe may have charged the card. Leave the top-up pending; the
        # reconciliation sweep credits or fails it from Stripe's record.
        logger.warning("auto_topup_outcome_unknown", topup_id=topup.id, exc_info=True)
        return None
    except (stripe.StripeError, StripeNotConfigured):
        await _fail_auto_topup(db, account, topup, "Payment processing failed")
        logger.warning("auto_topup_charge_failed", topup_id=topup.id, exc_info=True)
        return None

    topup.stripe_payment_intent_id = intent.id
    await topup.save(db)

    if intent.status == "succeeded":
        account.auto_topup_last_error = None
        await account.save(db)
        await finalize_topup(db, topup.id, intent.id)
        await db.refresh(topup)
        logger.info(
            "auto_topup_succeeded",
            topup_id=topup.id,
            user_id=owner_id,
            amount_cents=amount,
        )
        return topup

    # An off-session charge can't complete 3-D Secure, so treat anything other
    # than ``succeeded`` as a failure the owner must resolve with a new card.
    await _fail_auto_topup(
        db,
        account,
        topup,
        "Your saved card requires authentication. Update it to resume auto top-up.",
    )
    return None


def _low_balance_notify_link() -> str:
    from src.settings.settings import get_settings  # noqa: PLC0415

    base = (get_settings().FRONTEND_BASE_URL or "").rstrip("/")
    return f"{base}/settings/balance" if base else "/settings/balance"


def _low_balance_email_html(balance_cents: int, requester_name: str, link: str) -> str:
    owed = f"${abs(balance_cents) / 100:,.2f}"
    safe_owed = html.escape(owed)
    safe_requester_name = html.escape(requester_name)
    safe_link = html.escape(link)
    return (
        f"<p>{safe_requester_name} ran a screening that left your Fleetmule prepaid "
        f"balance negative.</p>"
        f"<p>Your balance is currently <strong>-{safe_owed}</strong>. New paid "
        f"screenings (MVR, PSP, Clearinghouse) may be paused until you add "
        f"funds.</p>"
        f'<p><a href="{safe_link}">Add funds</a> from your billing settings to '
        f"restore your balance.</p>"
    )


async def notify_billing_owner_low_balance(
    db: AsyncSession, *, carrier_id: int, requested_by: User
) -> int:
    """Email the billing owner + delegated managers that the balance is negative.

    Triggered by a non-owner member via the post-screening "Notify owner" button.
    Resolves the billing owner via ``carriers.owner_id`` (RBV2.9 —
    single-carrier-owner) and emails everyone who can add funds: the owner, while
    active, plus any delegated manager (holding both the Admin and Billing Manager roles on
    one of the owner's carriers). A no-op (returns 0) if the carrier has no
    owner, or the owner's balance is not actually negative. Each send is
    throttled to once per recipient per day through a date-stamped idempotency
    key so repeated clicks can't spam them. Returns the number of people emailed.
    """
    owner = await balance_service.resolve_billing_owner(db, carrier_id)
    if owner is None:
        logger.warning("notify_owner_no_owner", carrier_id=carrier_id)
        return 0

    account = await balance_service.get_account(db, owner.id)
    balance_cents = account.balance_cents if account else 0
    if balance_cents >= 0:
        # Owner already topped up (or never went negative) — nothing to nudge.
        logger.info(
            "notify_owner_low_balance",
            carrier_id=carrier_id,
            requested_by=requested_by.id,
            owner_id=owner.id,
            notified=0,
        )
        return 0

    today = datetime.now(UTC).date().isoformat()
    email_service = get_email_service()
    requester_name = sanitize_display_name(
        " ".join(
            p for p in [requested_by.first_name, requested_by.last_name] if p
        ).strip()
        or requested_by.email
    )
    subject = "Action needed: your Fleetmule balance is negative"
    link = _low_balance_notify_link()
    body_html = _low_balance_email_html(balance_cents, requester_name, link)
    rendered = render_branded_email(
        title=subject,
        body_html=body_html,
        cta=Cta(label="Add funds", url=link),
    )
    from_email = email_service.get_inbox("notifications")

    recipients = await balance_service.billing_manager_users(db, owner.id)
    if owner.is_active and all(r.id != owner.id for r in recipients):
        recipients.append(owner)

    notified = 0
    for recipient in recipients:
        if not recipient.email:
            continue
        try:
            await asyncio.to_thread(
                email_service._send_email_raw,
                to=recipient.email,
                subject=subject,
                html=rendered.html,
                text=rendered.text,
                from_email=from_email,
                # Per-recipient, per-day key — throttles each address separately.
                idempotency_key=f"balance-nudge:{recipient.id}:{today}",
                # A balance-status alert, not a receipt — unsubscribe headers
                # are allowed like any other status notification.
                # Account-status alert, not marketing: an opt-out would silently
                # suppress the only warning before screenings pause.
                unsubscribable=False,
            )
            notified += 1
        except Exception:
            logger.warning(
                "notify_owner_email_failed",
                carrier_id=carrier_id,
                owner_id=owner.id,
                recipient_id=recipient.id,
                exc_info=True,
            )

    logger.info(
        "notify_owner_low_balance",
        carrier_id=carrier_id,
        requested_by=requested_by.id,
        owner_id=owner.id,
        notified=notified,
    )
    return notified
