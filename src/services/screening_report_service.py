"""Shared helper for uploading screening report PDFs (PSP, MVR, etc.) to S3."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import structlog

from src.db.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from src.db.models.driver import LifecycleStage

logger = structlog.get_logger(__name__)

# Lifecycle stages that are still in the candidate/hiring pipeline.
# Documents for these drivers use entity_type="candidate" so they
# appear on the candidate documents tab in the frontend.
_CANDIDATE_STAGES = {
    LifecycleStage.lead,
    LifecycleStage.screening,
    LifecycleStage.background_check,
    LifecycleStage.offer,
    LifecycleStage.onboarding,
}


async def attach_screening_report(
    db,
    driver,
    pdf_bytes: bytes,
    *,
    document_type: str,
    filename: str,
    uploaded_by_id: str | None,
) -> tuple[str, int]:
    """Upload a screening report PDF to S3 and record as a document.

    Determines entity_type based on the driver's lifecycle stage:
    - Candidate stages (lead, screening, background_check, offer, onboarding)
      use entity_type="candidate".
    - All other stages (active, inactive, terminated) use entity_type="driver".

    The S3 upload is offloaded to a thread pool via ``asyncio.to_thread`` so
    the blocking boto3 call does not stall the event loop.

    The EntityDocument and EntityDocumentFile rows are flushed together in a
    single transaction and committed atomically, eliminating the orphan-document
    risk that would arise if the file row insert failed after the parent document
    row had already been committed.

    Returns:
        A tuple of (s3_key, entity_document_id).
    """
    from src.services.s3_service import get_s3_service

    now = datetime.now(UTC)

    # Use "candidate" entity_type for drivers still in the hiring pipeline
    # so the document appears on the frontend candidate documents tab.
    entity_type = (
        EntityType.candidate
        if getattr(driver, "lifecycle_stage", None) in _CANDIDATE_STAGES
        else EntityType.driver
    )
    entity_type_str = "candidates" if entity_type == EntityType.candidate else "drivers"

    s3_key = (
        f"clients/{driver.client_id}/{entity_type_str}"
        f"/{driver.id}/{document_type}/{filename}"
    )

    # Offload the blocking boto3 call to a thread pool so the event loop is
    # not stalled during the S3 network round-trip.
    await asyncio.to_thread(
        get_s3_service().upload_file, pdf_bytes, s3_key, "application/pdf"
    )
    logger.info(
        "screening_report_uploaded",
        s3_key=s3_key,
        driver_id=driver.id,
        document_type=document_type,
        entity_type=entity_type,
        size_bytes=len(pdf_bytes),
    )

    # Flush both the parent document and its file row in the same transaction
    # before committing.  If the doc_file flush fails the entire transaction
    # rolls back, preventing an orphan EntityDocument with no associated file.
    doc = EntityDocument(
        client_id=driver.client_id,
        entity_type=entity_type,
        entity_id=driver.id,
        document_type=document_type,
        status=DocumentStatus.valid,
        reviewed_at=now,
        reviewed_by_id=uploaded_by_id,
    )
    db.add(doc)
    await db.flush()  # populate doc.id without committing

    doc_file = EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=len(pdf_bytes),
        is_primary=True,
        uploaded_at=now,
        uploaded_by_id=uploaded_by_id,
    )
    db.add(doc_file)
    await db.flush()  # validate doc_file before committing

    # Commit both rows atomically now that both flushes succeeded.
    await db.commit()
    await db.refresh(doc)
    await db.refresh(doc_file)

    logger.info(
        "screening_report_document_created",
        document_id=doc.id,
        file_id=doc_file.id,
        driver_id=driver.id,
        document_type=document_type,
    )

    return s3_key, doc.id
