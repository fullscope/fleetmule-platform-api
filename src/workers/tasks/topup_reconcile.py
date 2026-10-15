"""Celery task: settle top-ups whose outcome was never learned.

A top-up is confirmed by the request that charges the card.  If that request
dies between the charge and the credit, or loses its connection to Stripe, the
top-up is left ``pending`` — possibly with the card charged — and no later
request would look at it again.  This sweep asks Stripe what happened to each
one and credits or fails it.  The logic lives in
:func:`src.services.billing_service.reconcile_pending_topups`.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="billing.reconcile_pending_topups",
    time_limit=300,
    soft_time_limit=240,
)
def reconcile_pending_topups() -> dict:
    """Check every stale pending top-up against Stripe."""
    return run_async(_reconcile_async())


async def _reconcile_async() -> dict:
    from src.services import billing_service

    async with get_async_db() as db:
        return await billing_service.reconcile_pending_topups(db, recover_session=True)
