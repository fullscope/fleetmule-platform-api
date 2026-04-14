"""Reusable service for running AI extraction on an existing document."""

from __future__ import annotations

import structlog
from fleetmule_core.models.document import EntityDocument
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import select

logger = structlog.get_logger(__name__)


async def extract_document_data(db: AsyncSession, document_id: int) -> dict:
    """Download a document file from S3, run vision AI extraction, and persist results.

    Steps:
    1. Load EntityDocument + its files from DB.
    2. Pick the primary file (is_primary=True) or fall back to the first file.
    3. Download the file bytes from S3.
    4. Run process_document() to extract structured data.
    5. Save the result to document.extracted_data and commit.
    6. Return the extracted data dict.

    Raises:
        ValueError: if the document has no files, S3 download fails, or extraction fails.
    """
    from fleetmule_core.integrations.s3 import get_s3_service

    from src.services.document_processor import process_document

    # Load document with files eagerly
    stmt = (
        select(EntityDocument)
        .where(EntityDocument.id == document_id)
        .options(selectinload(EntityDocument.files))
    )
    result = await db.execute(stmt)
    document = result.scalar_one_or_none()

    if document is None:
        raise ValueError(f"Document with id {document_id} not found")

    files = document.files or []
    if not files:
        raise ValueError(f"Document {document_id} has no attached files")

    # Prefer the primary file, fall back to the first
    primary = next((f for f in files if f.is_primary), files[0])

    logger.info(
        "document_extraction_start",
        document_id=document_id,
        s3_key=primary.s3_key,
        mime_type=primary.mime_type,
    )

    # Download from S3
    s3_service = get_s3_service()
    file_bytes = await s3_service.download_object(primary.s3_key)
    if file_bytes is None:
        raise ValueError(
            f"Failed to download file from S3 for document {document_id} "
            f"(key={primary.s3_key})"
        )

    # Run AI extraction
    try:
        extraction_result = await process_document(
            file_bytes, document_type_hint=document.document_type
        )
    except Exception as exc:
        logger.error(
            "document_extraction_failed",
            document_id=document_id,
            error=str(exc),
        )
        raise ValueError(
            f"AI extraction failed for document {document_id}: {exc}"
        ) from exc

    # Normalise to dict
    if isinstance(extraction_result, BaseModel):
        extracted_data: dict = extraction_result.model_dump(mode="json")
    elif isinstance(extraction_result, dict):
        extracted_data = extraction_result
    else:
        extracted_data = {"raw": str(extraction_result)}

    # Generate labels + summary (best-effort — never fail the extraction)
    from src.services.document_label_service import (
        generate_labels_and_summary,
        load_entity_context,
    )

    entity_context = await load_entity_context(
        db, document.entity_type, document.entity_id, document.client_id
    )

    try:
        labels, summary = await generate_labels_and_summary(
            extracted_data, document.document_type, entity_context
        )
    except Exception as exc:
        logger.warning(
            "label_generation_failed", document_id=document_id, error=str(exc)
        )
        labels, summary = [], ""

    # Persist all three
    document.extracted_data = extracted_data
    document.labels = labels
    document.summary = summary
    await document.save(db)

    logger.info(
        "document_extraction_complete",
        document_id=document_id,
        keys=list(extracted_data.keys()),
    )

    return extracted_data
