"""On-demand subscription receipt PDF generation + S3 storage.

Mirrors the top-up receipt flow in :mod:`src.services.billing_service`: the
download endpoint calls :func:`ensure_receipt_stored`, which builds the receipt
PDF (in ``fleetmule_core.services.billing.receipt_service``), uploads it to S3,
and persists ``receipt_s3_key`` on the payment row.  Idempotent — a payment that
already has a stored receipt returns the existing key untouched.

Unlike top-ups there is no background worker: subscription charges are recorded
by the Stripe webhook, and the receipt is produced lazily the first time the
owner downloads it.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.subscription import SubscriptionPayment
from fleetmule_core.models.user import User
from fleetmule_core.services.billing import balance_service, receipt_service
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()


async def _store_receipt_pdf(
    db: AsyncSession, payment: SubscriptionPayment, user: User
) -> str | None:
    """Build the receipt PDF, upload it to S3, and persist ``receipt_s3_key``.

    Returns the S3 key on success or ``None`` if the PDF couldn't be built or
    stored.  Best-effort: failures are logged, never raised.
    """
    # The owner's saved billing details fill the receipt's "Bill to" block.
    account = await balance_service.get_account(db, user.id)
    try:
        pdf_bytes = await asyncio.to_thread(
            receipt_service.build_subscription_receipt_pdf, payment, user, account
        )
    except Exception:
        logger.exception("subscription_receipt_pdf_failed", payment_id=payment.id)
        return None

    s3_key = f"users/{user.id}/receipts/subscription_{payment.id}.pdf"
    try:
        uploaded = await asyncio.to_thread(
            get_s3_service().upload_file, pdf_bytes, s3_key, "application/pdf"
        )
    except Exception:
        logger.exception("subscription_receipt_s3_error", payment_id=payment.id)
        uploaded = False
    if not uploaded:
        logger.error("subscription_receipt_s3_upload_failed", payment_id=payment.id)
        return None

    if not payment.receipt_number:
        payment.receipt_number = receipt_service.generate_subscription_receipt_number(
            payment
        )
    payment.receipt_s3_key = s3_key
    await payment.save(db)
    return s3_key


async def ensure_receipt_stored(
    db: AsyncSession, payment: SubscriptionPayment
) -> str | None:
    """Return the S3 key for the receipt PDF, generating it on demand if absent.

    Idempotent: returns the existing key untouched when one is already stored.
    """
    if payment.receipt_s3_key:
        return payment.receipt_s3_key

    user = await User.find(db, payment.user_id)
    if user is None:
        logger.warning("subscription_receipt_user_missing", payment_id=payment.id)
        return None

    return await _store_receipt_pdf(db, payment, user)
