"""Shared helper for uploading system-generated PDFs to the Documents tab.

Callers (background tasks, post-signing hooks, etc.) should wrap calls in
their own try/except so that failures are isolated and never block responses.
"""

from __future__ import annotations

import re

import structlog
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger(__name__)


def _s3_slug(value: str) -> str:
    """Sanitise a string for safe use as an S3 key segment.

    Replaces anything that is not alphanumeric, dot, hyphen, or underscore
    with an underscore.  This prevents path traversal (``..``), accidental
    sub-paths (``/``), and query-string confusion (``?``, ``#``).
    """
    return re.sub(r"[^a-zA-Z0-9._\-]", "_", value)


async def upload_system_document(
    db: AsyncSession,
    *,
    client_id: int,
    entity_type: EntityType,
    entity_id: int,
    document_type: str,
    pdf_bytes: bytes,
    filename: str,
    status: DocumentStatus = DocumentStatus.valid,
    notes: str | None = None,
    skip_if_exists: bool = False,
    commit: bool = True,
) -> EntityDocument | None:
    """Upload a system-generated PDF and create EntityDocument + EntityDocumentFile records.

    Args:
        db: Async database session.
        client_id: Tenant ID.
        entity_type: Target entity type (driver, candidate, vehicle, carrier).
        entity_id: PK of the target entity.
        document_type: Human-readable document type string (e.g. "Driver application for employment").
        pdf_bytes: Raw PDF content to upload.
        filename: Destination filename in S3 and stored on the file record.
        status: Initial document status; defaults to ``valid`` for system-generated docs.
        notes: Optional notes stored on the EntityDocument record.
        skip_if_exists: When ``True``, check for an existing document with the same
            client_id + entity_type + entity_id + document_type before creating a new one.
            If one is found, log and return ``None`` without creating duplicates.
        commit: When ``True`` (default), persist records via ``.save(db)`` (commit +
            refresh).  When ``False``, use ``db.add() + await db.flush()`` so the
            caller controls the transaction boundary.

    Returns:
        The newly created EntityDocument, or ``None`` if skipped due to ``skip_if_exists``.

    Raises:
        Exception: Any exception is allowed to propagate so callers can decide how to handle it.
    """
    if skip_if_exists:
        existing_result = await db.execute(
            select(EntityDocument).where(
                EntityDocument.client_id == client_id,
                EntityDocument.entity_type == entity_type,
                EntityDocument.entity_id == entity_id,
                EntityDocument.document_type == document_type,
            )
        )
        existing = existing_result.scalars().first()
        if existing is not None:
            logger.info(
                "document_upload_skipped_already_exists",
                client_id=client_id,
                entity_type=entity_type.value,
                entity_id=entity_id,
                document_type=document_type,
                existing_document_id=existing.id,
            )
            return None

    safe_doc_type = _s3_slug(document_type)
    safe_filename = _s3_slug(filename)
    s3_key = f"clients/{client_id}/{entity_type.value}/{entity_id}/{safe_doc_type}/{safe_filename}"

    s3_service = get_s3_service()
    success = s3_service.upload_file(
        file_content=pdf_bytes,
        object_name=s3_key,
        content_type="application/pdf",
    )
    if not success:
        raise RuntimeError(f"S3 upload failed for system document: {s3_key}")

    document = EntityDocument(
        client_id=client_id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        notes=notes,
    )
    if commit:
        await document.save(db)
    else:
        db.add(document)
        await db.flush()

    file_record = EntityDocumentFile(
        document_id=document.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=len(pdf_bytes),
        is_primary=True,
    )
    if commit:
        await file_record.save(db)
    else:
        db.add(file_record)
        await db.flush()

    logger.info(
        "system_document_uploaded",
        client_id=client_id,
        entity_type=entity_type.value,
        entity_id=entity_id,
        document_type=document_type,
        document_id=document.id,
        s3_key=s3_key,
    )
    return document
