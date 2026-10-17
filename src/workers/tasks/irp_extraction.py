"""Celery task: extract IRP data from uploaded documents."""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

CONFIDENCE_THRESHOLD = 0.7


@app.task(
    name="src.workers.tasks.irp_extraction.run_irp_extraction",
    bind=True,
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    soft_time_limit=180,
    time_limit=240,
    queue="permits",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_irp_extraction(
    self,
    document_id: int | None,
    vehicle_id: int,
    client_id: int,
) -> dict:
    """Extract IRP registration data from a document and persist the result.

    Args:
        document_id: PK of the ``entity_documents`` record to read bytes from.
            May be ``None`` if the document has not been attached yet (in which
            case the task creates/updates a stub record with zero confidence).
        vehicle_id: PK of the vehicle the IRP card belongs to.
        client_id: PK of the carrier (tenant isolation).
    """
    try:
        return run_async(_run_extraction(document_id, vehicle_id, client_id))
    except Exception as exc:
        logger.error(
            "irp_extraction_task_failed",
            document_id=document_id,
            vehicle_id=vehicle_id,
            client_id=client_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            run_async(
                _save_extraction_error(
                    vehicle_id, client_id, document_id, f"Max retries exceeded: {exc}"
                )
            )
            raise


async def _run_extraction(
    document_id: int | None,
    vehicle_id: int,
    client_id: int,
) -> dict:
    """Load document bytes, run extraction, persist VehicleIrpData."""
    from datetime import UTC, datetime

    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.models.irp_data import VehicleIrpData
    from fleetmule_core.services.irp_extraction_service import (
        CONFIDENCE_THRESHOLD,
        extract_irp_data,
    )
    from sqlmodel import select

    from src.services.permit_document_service import filed_under_another_record

    async with get_async_db() as db:
        # ── Load or create the IRP data record ────────────────────────────────
        stmt = (
            select(VehicleIrpData)
            .where(VehicleIrpData.client_id == client_id)
            .where(VehicleIrpData.vehicle_id == vehicle_id)
        )
        result = await db.execute(stmt)
        irp_data = result.scalars().first()

        if irp_data is None:
            irp_data = VehicleIrpData(
                client_id=client_id,
                vehicle_id=vehicle_id,
                document_id=document_id,
            )

        # ── Fetch document bytes ───────────────────────────────────────────────
        document_bytes = b""
        content_type = "application/pdf"

        if document_id is not None:
            document = await EntityDocument.find(db, document_id)
            # Repeats the route's checks: a record written before the route had
            # them can still name another carrier's document, or one filed
            # under another record.
            if document is None or document.client_id != client_id:
                logger.warning(
                    "irp_extraction_document_not_found",
                    document_id=document_id,
                    vehicle_id=vehicle_id,
                )
                irp_data.raw_extracted_data = {
                    "error": f"Document {document_id} not found"
                }
                irp_data.extraction_confidence = 0.0
                irp_data.extracted_at = datetime.now(UTC)
                await irp_data.save(db)
                return {"success": False, "error": "Document not found"}
            if filed_under_another_record(document, vehicle_id=vehicle_id):
                logger.warning(
                    "irp_extraction_document_filed_elsewhere",
                    document_id=document_id,
                    vehicle_id=vehicle_id,
                )
                irp_data.raw_extracted_data = {
                    "error": f"Document {document_id} is filed under another record"
                }
                irp_data.extraction_confidence = 0.0
                irp_data.extracted_at = datetime.now(UTC)
                await irp_data.save(db)
                return {
                    "success": False,
                    "error": "Document is filed under another record",
                }

            # Attempt to load bytes from the document's S3 key or stored bytes.
            # EntityDocument stores the S3 key; we do a best-effort fetch here.
            try:
                document_bytes, content_type = await _fetch_document_bytes(document)
            except Exception as fetch_exc:
                logger.warning(
                    "irp_extraction_fetch_failed",
                    document_id=document_id,
                    error=str(fetch_exc),
                )
                # Proceed with empty bytes — extraction will return low confidence.

        # ── Run AI extraction ──────────────────────────────────────────────────
        usages: list = []
        extraction_result = await extract_irp_data(
            document_bytes, content_type, on_usage=usages.append
        )

        # ── Persist results ────────────────────────────────────────────────────
        irp_data.document_id = document_id
        irp_data.irp_account_number = extraction_result.irp_account_number
        irp_data.registered_weight_lbs = extraction_result.registered_weight_lbs
        irp_data.registered_states = extraction_result.registered_states
        irp_data.cab_card_number = extraction_result.cab_card_number
        irp_data.effective_date = extraction_result.effective_date
        irp_data.expiry_date = extraction_result.expiry_date
        irp_data.fleet_number = extraction_result.fleet_number
        irp_data.usdot_number = extraction_result.usdot_number
        irp_data.extracted_at = extraction_result.extracted_at
        irp_data.extraction_confidence = extraction_result.extraction_confidence
        irp_data.raw_extracted_data = extraction_result.raw_extracted_data

        await irp_data.save(db)

        await _record_extraction_usage(db, client_id, vehicle_id, usages)

        logger.info(
            "irp_extraction_persisted",
            vehicle_id=vehicle_id,
            client_id=client_id,
            confidence=extraction_result.extraction_confidence,
            irp_id=irp_data.id,
        )

        # ── Low-confidence: create ops task for manual review ──────────────────
        if extraction_result.extraction_confidence < CONFIDENCE_THRESHOLD:
            await _create_review_task(db, irp_data, extraction_result.extraction_error)

        return {
            "success": True,
            "irp_data_id": irp_data.id,
            "confidence": extraction_result.extraction_confidence,
        }


async def _record_extraction_usage(
    db, client_id: int, vehicle_id: int, usages: list
) -> None:
    """Book the extraction's tokens against the carrier, stamped with the model
    that answered.  The extraction ran without recording anything before; a
    failed write is logged and never fails the task."""
    if not usages:
        return
    try:
        from fleetmule_core.services.usage.llm_usage import (
            CATEGORY_IRP_EXTRACTION,
        )
        from fleetmule_core.services.usage.usage_service import record_usage

        usage = usages[-1]
        if not (usage.input_tokens or usage.output_tokens):
            return
        await record_usage(
            db=db,
            carrier_id=client_id,
            user_id=None,
            category=CATEGORY_IRP_EXTRACTION,
            source="irp_extraction",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            model_spec=usage.model_spec,
            cost_usd=usage.cost,
            metadata={"vehicle_id": vehicle_id},
        )
    except Exception:
        logger.warning(
            "irp_extraction_usage_record_failed",
            vehicle_id=vehicle_id,
            client_id=client_id,
            exc_info=True,
        )


async def _fetch_document_bytes(document) -> tuple[bytes, str]:
    """Attempt to download document bytes from S3.

    Returns ``(bytes, content_type)``.  Falls back to empty bytes if the
    document has no S3 key or the download fails.
    """
    from fleetmule_core.settings import get_settings

    settings = get_settings()
    s3_key = getattr(document, "s3_key", None) or getattr(document, "file_path", None)
    content_type = (
        getattr(document, "content_type", "application/pdf") or "application/pdf"
    )

    if not s3_key:
        return b"", content_type

    try:
        import boto3

        s3 = boto3.client("s3")
        bucket = settings.AWS_S3_BUCKET_NAME
        response = s3.get_object(Bucket=bucket, Key=s3_key)
        return response["Body"].read(), content_type
    except Exception as exc:
        logger.warning(
            "irp_extraction_s3_fetch_failed",
            s3_key=s3_key,
            error=str(exc),
        )
        return b"", content_type


async def _create_review_task(db, irp_data, extraction_error: str | None) -> None:
    """Create an ops task so a human reviews the low-confidence extraction."""
    from fleetmule_core.models.task import TaskPriority

    error_note = f"\nExtraction error: {extraction_error}" if extraction_error else ""
    confidence_pct = int((irp_data.extraction_confidence or 0.0) * 100)

    from fleetmule_core.services import agent_task_service
    from fleetmule_core.services.assignee_resolver import (
        Capability,
        resolve_assignee,
    )

    assignment = await resolve_assignee(
        db,
        carrier_id=irp_data.client_id,
        entity_type="vehicle",
        entity_id=irp_data.vehicle_id,
        capability=Capability.permits,
    )
    # One review task per IRP record: a retried extraction that is again low
    # confidence is the same fact.
    task, _ = await agent_task_service.create_or_touch(
        db,
        client_id=irp_data.client_id,
        dedup_key=f"irp_review:{irp_data.id}",
        title=f"IRP extraction review required — vehicle #{irp_data.vehicle_id}",
        description=(
            f"AI extraction returned low confidence ({confidence_pct}%) "
            f"for IRP data on vehicle #{irp_data.vehicle_id}.\n"
            f"IRP data record id: {irp_data.id}{error_note}\n"
            "Please review and correct the extracted fields manually."
        ),
        module="permits",
        linked_entity_type="vehicle",
        linked_entity_id=irp_data.vehicle_id,
        assignment=assignment,
        priority=TaskPriority.normal,
        source_row=f"vehicle_irp_data:{irp_data.id}",
    )
    await db.commit()

    logger.info(
        "irp_extraction_review_task_created",
        task_id=task.id,
        irp_data_id=irp_data.id,
        vehicle_id=irp_data.vehicle_id,
        confidence=irp_data.extraction_confidence,
    )


async def _save_extraction_error(
    vehicle_id: int, client_id: int, document_id: int | None, error: str
) -> None:
    """Persist an error state on the IRP data record after max retries."""
    from datetime import UTC, datetime

    from fleetmule_core.models.irp_data import VehicleIrpData
    from sqlmodel import select

    async with get_async_db() as db:
        stmt = (
            select(VehicleIrpData)
            .where(VehicleIrpData.client_id == client_id)
            .where(VehicleIrpData.vehicle_id == vehicle_id)
        )
        result = await db.execute(stmt)
        irp_data = result.scalars().first()

        if irp_data is None:
            irp_data = VehicleIrpData(
                client_id=client_id,
                vehicle_id=vehicle_id,
                document_id=document_id,
            )

        irp_data.extraction_confidence = 0.0
        irp_data.extracted_at = datetime.now(UTC)
        irp_data.raw_extracted_data = {"error": error, "source": "max_retries_exceeded"}
        await irp_data.save(db)
