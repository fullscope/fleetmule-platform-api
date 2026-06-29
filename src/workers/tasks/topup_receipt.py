"""Celery task: generate a topup receipt PDF, store it in S3, and email it.

Receipts are normally generated **inline** by
:func:`src.services.billing_service.finalize_topup_succeeded` the moment a top-up
succeeds, so no worker is required for the happy path.  This task delegates to
the same idempotent routine and exists as a backfill/retry hook — e.g. to (re)generate
a receipt for a topup whose inline delivery failed (S3 outage, etc.).
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.billing import Topup

from src.services.billing_service import generate_and_deliver_receipt
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(
    name="billing.send_topup_receipt",
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    time_limit=120,
    soft_time_limit=100,
)
def send_topup_receipt(topup_id: int) -> None:
    """Build + store + email the receipt PDF for a succeeded topup."""
    run_async(_send_topup_receipt_async(topup_id))


async def _send_topup_receipt_async(topup_id: int) -> None:
    async with get_async_db() as db:
        topup = await Topup.find(db, topup_id)
        if topup is None:
            logger.warning("topup_receipt_topup_missing", topup_id=topup_id)
            return
        await generate_and_deliver_receipt(db, topup)
