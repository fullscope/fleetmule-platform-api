"""Celery task: read a CDL as soon as it is filed (ENG-952).

A paid MVR or PSP order is checked against the licence number extraction
stored for the CDL on file (fleetmule-core's ``verify_license_against_cdl``),
and that check never extracts — a read takes tens of seconds, which the order
paths cannot spend. A CDL filed without ``use_ai`` was otherwise left to the
daily ``document_ai_backfill``, up to a day away — ENG-952's CDL was still
unread when its MVR went out the next day.

The upload route queues this for every CDL-slot document it files without
extracting, and fleetmule-core's ``enqueue_cdl_read`` queues it by name for
callers outside this app. A row already read by then is left alone; otherwise
the read goes through the backfill's per-document step, so it is metered and
a failure is recorded on the row the same way.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.cdl_extraction.extract_cdl_document",
    # A read is usually well under a minute; the tail measured on the extract
    # route runs to about four.
    soft_time_limit=330,
    time_limit=360,
)
def extract_cdl_document(document_id: int, client_id: int) -> dict:
    return run_async(_extract(document_id, client_id))


async def _extract(document_id: int, client_id: int) -> dict:
    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.services.usage.constants import CATEGORY_DOCUMENT_AI
    from fleetmule_core.services.usage.usage_service import check_credit_limit

    from src.workers.tasks.automation_runner import _process_backfill_document

    async with get_async_db() as db:
        doc = await EntityDocument.find(db, document_id)
        if doc is None or doc.client_id != client_id:
            return {"status": "missing"}
        if doc.extracted_data is not None:
            # Read already — by ``use_ai``, a manual extract or the backfill.
            return {"status": "already_extracted"}

        allowed, used, limit = await check_credit_limit(
            db, client_id, CATEGORY_DOCUMENT_AI
        )
        if not allowed:
            # Left unread, as the backfill leaves it; the order check then
            # lets orders through unverified, which it logs.
            logger.info(
                "cdl_extraction_credit_exhausted",
                client_id=client_id,
                document_id=document_id,
                used=used,
                limit=limit,
            )
            return {"status": "credit_exhausted"}

        result = await _process_backfill_document(
            db, document_id, client_id, trigger="cdl_upload"
        )

    if result["status"] == "success":
        # A read is what dates the CDL and can move an older one out of the
        # slot; the upload's own rescan ran before either, so an expiry alert
        # on the licence it replaced would otherwise stay up until the next
        # scheduled scan.
        _rescan_compliance(client_id)
    return {"status": result["status"]}


def _rescan_compliance(client_id: int) -> None:
    try:
        from src.workers.tasks.driver_post_save import run_compliance_scan

        run_compliance_scan.delay(client_id)
    except Exception:
        logger.warning(
            "cdl_extraction_rescan_dispatch_failed",
            client_id=client_id,
            exc_info=True,
        )
