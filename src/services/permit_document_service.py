"""Permit document service — uploads and attaches permit documents to vehicles."""

from datetime import UTC, datetime

import structlog
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.permit import VehiclePermit
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.permit_document_types import (
    canonical_permit_document_type,
    permit_doc_types_for,
)

logger = structlog.get_logger()


def filed_under_another_record(document: EntityDocument, *, vehicle_id: int) -> bool:
    """Whether ``document`` is filed under a record other than ``vehicle_id``.

    A document read into a vehicle's own data may be filed under that vehicle,
    under the carrier, or under nothing yet (an upload awaiting its link). One
    filed under another vehicle, a driver or an inspection describes that
    record, so reading it copies that record's details onto this vehicle. The
    carrier check is the caller's, since it decides whether the id may be
    acknowledged at all.
    """
    if document.entity_id is None or document.entity_type == EntityType.carrier:
        return False
    return not (
        document.entity_type == EntityType.vehicle and document.entity_id == vehicle_id
    )


async def supersede_existing_permit_documents(
    db: AsyncSession,
    *,
    client_id: int,
    vehicle_id: int,
    permit_type: str,
    exclude_document_id: int | None = None,
) -> int:
    """Mark older permit documents of this permit_type on this vehicle as
    no-longer-current, so repeated fetch/automation runs don't accumulate
    duplicate ``pending_review`` rows for the same permit portal.

    ``EntityDocument.status`` has no dedicated "superseded" value (adding one
    requires a native Postgres enum migration in fleetmule-core, which is out
    of scope here), and ``rejected`` already has a distinct meaning — a
    reviewer explicitly rejected the document as invalid, not "a fresher copy
    exists". ``DocumentStatus.expired`` is the closest fit: it correctly
    communicates "this is no longer the document to look at" without
    implying human rejection, and permit documents from this flow never carry
    an ``expiry_date`` so it won't be silently flipped back or conflict with
    the automatic ``_expire_document_if_due`` compliance check. Old rows are
    kept (not deleted) for audit history.

    Matches the canonical document_type plus the legacy ``"{permit_type}
    Permit"`` / ``"{portal display name} Permit"`` forms, case-insensitively,
    so nothing this system previously wrote is missed.

    Aliases are deliberately excluded (``include_aliases=False``): an alias
    such as "Clean air emissions certificate" names a document an operator
    filed themselves under a different required-document card. It counts as
    the vehicle having the permit, but expiring it here would destroy a record
    we never created.

    Returns the number of documents superseded.
    """
    forms = permit_doc_types_for(permit_type, include_aliases=False)
    stmt = select(EntityDocument).where(
        EntityDocument.client_id == client_id,
        EntityDocument.entity_type == EntityType.vehicle,
        EntityDocument.entity_id == vehicle_id,
        func.lower(EntityDocument.document_type).in_(forms),
        EntityDocument.status != DocumentStatus.rejected,
        EntityDocument.status != DocumentStatus.expired,
    )
    if exclude_document_id is not None:
        stmt = stmt.where(EntityDocument.id != exclude_document_id)

    result = await db.execute(stmt)
    superseded_count = 0
    today = datetime.now(UTC).date().isoformat()
    for doc in result.scalars().all():
        doc.status = DocumentStatus.expired
        supersede_note = f"Superseded by a newer permit document fetched on {today}."
        doc.notes = f"{doc.notes}\n\n{supersede_note}" if doc.notes else supersede_note
        await doc.save(db)
        superseded_count += 1
        logger.info(
            "permit_document_superseded",
            document_id=doc.id,
            client_id=client_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
        )
    return superseded_count


async def attach_permit_document(
    db: AsyncSession,
    permit: VehiclePermit,
    document_bytes: bytes,
    filename: str = "permit.pdf",
    content_type: str = "application/pdf",
) -> EntityDocument:
    """Upload permit document to S3, create EntityDocument + EntityDocumentFile, and link to permit."""
    s3_key = f"permits/{permit.client_id}/{permit.vehicle_id}/{permit.id}/{filename}"

    s3_service = get_s3_service()
    s3_service.upload_file(
        file_content=document_bytes,
        object_name=s3_key,
        content_type=content_type,
    )

    # Supersede any earlier permit document of the same type on this vehicle
    # before creating the new one, so re-runs of the automation don't
    # accumulate duplicate pending_review rows (see permit_document_types.py
    # and supersede_existing_permit_documents docstrings).
    await supersede_existing_permit_documents(
        db,
        client_id=permit.client_id,
        vehicle_id=permit.vehicle_id,
        permit_type=str(permit.permit_type),
    )

    # Create EntityDocument
    doc = EntityDocument(
        client_id=permit.client_id,
        entity_type=EntityType.vehicle,
        entity_id=permit.vehicle_id,
        document_type=canonical_permit_document_type(str(permit.permit_type)),
    )
    await doc.save(db)

    # Create EntityDocumentFile
    doc_file = EntityDocumentFile(
        document_id=doc.id,
        filename=filename,
        mime_type=content_type,
        size_bytes=len(document_bytes),
        s3_key=s3_key,
        is_primary=True,
    )
    await doc_file.save(db)

    # Link permit to document
    permit.document_id = doc.id
    await permit.save(db)

    logger.info(
        "permit_document_attached",
        permit_id=permit.id,
        document_id=doc.id,
        s3_key=s3_key,
    )
    return doc
