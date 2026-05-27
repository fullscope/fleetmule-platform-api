"""Celery task: run AI extraction on an uploaded document."""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.document_extraction.run_document_extraction",
    bind=True,
    soft_time_limit=600,
    time_limit=660,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_document_extraction(self, document_id: int) -> dict:
    """Run AI extraction on an uploaded document in the background.

    This task is dispatched by the upload endpoint so that slow Gemini calls
    never block the HTTP response. Extraction is best-effort: failures are
    logged and the document record is still visible to users without extracted data.
    """
    try:
        return run_async(_run_extraction(document_id))
    except Exception as exc:
        logger.warning(
            "document_extraction_task_failed",
            document_id=document_id,
            error=str(exc),
            exc_info=True,
        )
        raise


async def _run_extraction(document_id: int) -> dict:
    from fleetmule_core.services.docs.documents import extract_document_data

    async with get_async_db() as db:
        logger.info("document_extraction_bg_start", document_id=document_id)
        await extract_document_data(db, document_id)
        logger.info("document_extraction_bg_complete", document_id=document_id)
        return {"success": True, "document_id": document_id}
