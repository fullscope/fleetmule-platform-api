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
from datetime import UTC, datetime

import structlog
from fleetmule_core.integrations.email import get_email_service
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.billing import LedgerEntryType, Topup, TopupStatus
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service, receipt_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()


async def _find_topup_by_intent(
    db: AsyncSession, payment_intent_id: str
) -> Topup | None:
    result = await db.exec(
        select(Topup).where(Topup.stripe_payment_intent_id == payment_intent_id)
    )
    return result.first()


def _receipt_email_html(topup: Topup, receipt_number: str) -> str:
    amount = f"${topup.amount_cents / 100:,.2f}"
    return (
        f"<p>Thanks for your payment.</p>"
        f"<p>Your balance top-up of <strong>{amount}</strong> was successful. "
        f"Your receipt (<strong>{receipt_number}</strong>) is attached as a PDF "
        f"and is also available to download from your account billing history.</p>"
    )


async def _store_receipt_pdf(
    db: AsyncSession, topup: Topup, user: User
) -> tuple[str, bytes] | None:
    """Build the receipt PDF, upload it to S3, and persist ``receipt_s3_key``.

    Returns ``(s3_key, pdf_bytes)`` on success or ``None`` if the PDF couldn't be
    built or stored.  Best-effort: failures are logged, never raised.
    """
    # Build the PDF (blocking — run off the event loop).
    try:
        pdf_bytes = await asyncio.to_thread(
            receipt_service.build_receipt_pdf, topup, user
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
        try:
            pdf_bytes = await asyncio.to_thread(
                receipt_service.build_receipt_pdf, topup, user
            )
        except Exception:
            logger.exception("topup_receipt_pdf_failed", topup_id=topup.id)
            return
    else:
        stored = await _store_receipt_pdf(db, topup, user)
        if stored is None:
            return
        _, pdf_bytes = stored

    receipt_number = (
        topup.receipt_number or receipt_service.generate_receipt_number(topup)
    )

    # Email it (raw bytes — providers handle encoding).
    try:
        email_service = get_email_service()
        await asyncio.to_thread(
            email_service._send_email_raw,
            to=user.email,
            subject=f"Your Fleetmule receipt {receipt_number}",
            html=_receipt_email_html(topup, receipt_number),
            from_email=email_service.get_inbox("notifications"),
            attachments=[{"filename": f"{receipt_number}.pdf", "content": pdf_bytes}],
            idempotency_key=f"topup-receipt-{topup.id}",
        )
        topup.receipt_emailed_at = datetime.now(UTC)
        await topup.save(db)
    except Exception:
        logger.warning("topup_receipt_email_failed", topup_id=topup.id, exc_info=True)

    logger.info("topup_receipt_delivered", topup_id=topup.id)


async def finalize_topup_succeeded(
    db: AsyncSession, payment_intent_id: str
) -> Topup | None:
    """Mark a topup succeeded, credit the balance, and email a receipt.

    Idempotent: a topup already in ``succeeded`` state is returned unchanged so
    a retried confirmation never double-credits the balance.
    """
    topup = await _find_topup_by_intent(db, payment_intent_id)
    if topup is None:
        logger.warning("topup_finalize_unknown_intent", intent=payment_intent_id)
        return None
    if topup.status == TopupStatus.succeeded:
        return topup

    topup.status = TopupStatus.succeeded
    topup.receipt_number = receipt_service.generate_receipt_number(topup)
    await topup.save(db)

    await balance_service.credit(
        db,
        topup.user_id,
        topup.amount_cents,
        entry_type=LedgerEntryType.topup,
        description=f"Balance top-up {topup.receipt_number}",
        topup_id=topup.id,
        reference=payment_intent_id,
        created_by=topup.created_by,
    )
    logger.info(
        "topup_succeeded",
        topup_id=topup.id,
        user_id=topup.user_id,
        amount_cents=topup.amount_cents,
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
