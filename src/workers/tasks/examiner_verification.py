"""Celery task: verify a medical card's examiner once it has been read (NRCME-4).

Queued by the upload / extract / backfill / application-scan hooks through
``src.services.examiner_verification.dispatch_examiner_verification`` whenever
a 10-digit National Registry number was read off a medical card.

Idempotent on ``(document, registry number, exam date)``: a triple that already
has a row is returned without a live lookup (each cold token is a paid
CapSolver solve). A registry failure is retried a bounded number of times and
never persisted, so it can never read as "not found".

Default queue on purpose: no ``task_routes`` entry and not an agent task, so it
only ever goes to a queue the standard worker consumes.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

#: Seconds before retry 1, 2 and 3 (``max_retries=3``). Every value must stay
#: under the Redis broker's 3600 s visibility timeout: a longer ETA is
#: redelivered while still waiting and would run more than once.
RETRY_COUNTDOWNS = (300, 900, 2700)


@app.task(
    name="src.workers.tasks.examiner_verification.verify_medical_card_examiner",
    bind=True,
    max_retries=3,
    # A cold token is a CapSolver solve plus two HTTP calls.
    soft_time_limit=150,
    time_limit=180,
)
def verify_medical_card_examiner(
    self, document_id: int, client_id: int, source: str = "upload"
) -> dict:
    from fleetmule_core.integrations.nrcme import NrcmeError

    try:
        result = run_async(_verify(document_id, client_id, source))
    except NrcmeError as exc:
        return _retry_or_give_up(self, exc, document_id, client_id)
    if result.get("status") == "verified":
        _rescan_compliance(client_id)
    return result


def _retry_or_give_up(task, exc, document_id: int, client_id: int) -> dict:
    attempt = task.request.retries
    if attempt >= task.max_retries:
        logger.warning(
            "examiner_verification_gave_up",
            document_id=document_id,
            client_id=client_id,
            error=type(exc).__name__,
            detail=getattr(exc, "detail", ""),
        )
        return {"status": "registry_unavailable"}
    countdown = RETRY_COUNTDOWNS[min(attempt, len(RETRY_COUNTDOWNS) - 1)]
    logger.info(
        "examiner_verification_retry",
        document_id=document_id,
        attempt=attempt + 1,
        countdown=countdown,
        error=type(exc).__name__,
    )
    raise task.retry(exc=exc, countdown=countdown)


async def _verify(document_id: int, client_id: int, source: str) -> dict:
    from fleetmule_core.integrations.nrcme import NrcmeInvalidRegistryNumberError
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.models.medical_examiner_verification import (
        ExaminerVerificationSource,
    )
    from fleetmule_core.services import medical_examiner_verification_service as store

    from src.services.examiner_verification import (
        ExaminerVerificationNotApplicable,
        should_auto_verify,
        stored_driver_check,
        verify_document_examiner,
    )

    async with get_async_db() as db:
        document = await EntityDocument.find(db, document_id)
        if document is None or document.client_id != client_id:
            return {"status": "missing"}
        client = await Carrier.find(db, client_id)
        if client is None:
            return {"status": "missing"}
        if not should_auto_verify(document):
            return {"status": "skipped"}

        number = store.extracted_registry_number(document)
        existing = await store.find_for_key(
            db,
            document_id=document.id,
            registry_number=number,
            exam_date=store.extracted_exam_date(document),
        )
        # A check of the same number and date stored under another of the
        # driver's cards is copied onto this one: no lookup and no new PDF
        # (the copy still syncs the examiner alert), and the status reported
        # is ``already_verified``.
        reused = existing is not None or (
            await stored_driver_check(
                db,
                client_id=client_id,
                driver_id=document.entity_id,
                registry_number=number,
                exam_date=store.extracted_exam_date(document),
            )
            is not None
        )
        try:
            row = await verify_document_examiner(
                db,
                client=client,
                document=document,
                source=ExaminerVerificationSource(source),
                user=None,
                force_lookup=False,
            )
        except (NrcmeInvalidRegistryNumberError, ExaminerVerificationNotApplicable):
            return {"status": "skipped"}
        # The service already committed the row and PDF; this commits whatever
        # the alert sync or a no-op path left pending.
        await db.commit()
        if reused:
            return {"status": "already_verified"}
        return {"status": "verified", "outcome": str(row.outcome)}


def _rescan_compliance(client_id: int) -> None:
    try:
        from src.workers.tasks.driver_post_save import run_compliance_scan

        run_compliance_scan.delay(client_id)
    except Exception:
        logger.warning(
            "examiner_verification_rescan_dispatch_failed",
            client_id=client_id,
            exc_info=True,
        )
