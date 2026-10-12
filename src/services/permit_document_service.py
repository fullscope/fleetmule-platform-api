"""Permit document service — uploads and attaches permit documents to vehicles."""

from datetime import UTC, datetime
from uuid import uuid4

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


async def current_permit_document(
    db: AsyncSession,
    *,
    client_id: int,
    vehicle_id: int,
    permit_type: str,
) -> EntityDocument | None:
    """The vehicle's live permit document for this portal, or ``None``.

    "Live" is the complement of what :func:`supersede_existing_permit_documents`
    acts on — same document_type forms, same exclusion of ``rejected``
    (a reviewer's explicit verdict) and ``expired`` (already superseded) — so a
    document this returns is exactly one the next attach would have superseded.
    Newest first, since older live copies pre-date the supersede behaviour.
    """
    forms = permit_doc_types_for(permit_type, include_aliases=False)
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client_id,
            EntityDocument.entity_type == EntityType.vehicle,
            EntityDocument.entity_id == vehicle_id,
            func.lower(EntityDocument.document_type).in_(forms),
            EntityDocument.status != DocumentStatus.rejected,
            EntityDocument.status != DocumentStatus.expired,
        )
        .order_by(EntityDocument.created_at.desc(), EntityDocument.id.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().first()


def _is_portal_written(file: EntityDocumentFile) -> bool:
    """Whether a file row describes a PDF one of the permit flows wrote.

    Keys are the discriminator, because they are namespaced per writer: this
    service writes ``permits/…``, the browser-automation and portal endpoints
    write ``clients/{id}/vehicle/{id}/Permit/…``, and an operator's own upload
    is filed under its *document type* (``…/{sanitized document_type}/…``), so
    it can never land in either namespace. An operator who files a permit scan
    themselves keeps it — a fetch must never overwrite a human's file.
    """
    return file.s3_key.startswith("permits/") or "/Permit/" in file.s3_key


async def _file_to_refresh(
    db: AsyncSession, document: EntityDocument
) -> EntityDocumentFile | None:
    """The file row a refreshed permit PDF should overwrite, if any.

    Prefers a portal-written primary file, then a lone portal-written file
    (documents written by the browser-automation path carry one file and no
    primary flag). Every write goes to a fresh key, so the row is re-pointed at
    the new object rather than describing one overwritten in place. When
    nothing qualifies — an operator's own upload, or files they added through
    ``create_document_file`` — the caller appends instead of overwriting.
    """
    result = await db.execute(
        select(EntityDocumentFile).where(EntityDocumentFile.document_id == document.id)
    )
    files = list(result.scalars().all())
    portal_written = [f for f in files if _is_portal_written(f)]
    for f in portal_written:
        if f.is_primary:
            return f
    return portal_written[0] if len(portal_written) == 1 else None


async def attach_permit_document(
    db: AsyncSession,
    permit: VehiclePermit,
    document_bytes: bytes,
    filename: str = "permit.pdf",
    content_type: str = "application/pdf",
    *,
    refresh_current: bool = False,
) -> EntityDocument:
    """Upload permit document to S3, create EntityDocument + EntityDocumentFile, and link to permit.

    With ``refresh_current=True`` the vehicle's existing live permit document
    for this portal (see :func:`current_permit_document`) is refreshed in place
    — the fresh bytes overwrite its primary file row — instead of a new
    ``EntityDocument`` being created and the old one superseded. Callers that
    re-read the *same* permit from the portal (inventory fetch) pass it, so a
    carrier re-running "Fetch Inventory" keeps one permit document per vehicle
    instead of collecting a new copy per run (ENG-756). Acquisition paths
    (automation, renewal) leave it ``False``: the permit they just obtained and
    paid for is genuinely a new document, and the one it replaces is worth
    keeping as superseded history.

    Byte-comparing old and new to skip the upload was considered and rejected:
    portals that render the permit with ``page.pdf()`` (Kentucky) emit
    different bytes for identical content on every run, so a content hash would
    never match there — precisely the carrier and portal that reported this.
    """
    # One object per write. A renewal re-attaches under the same permit id and
    # usually the same filename, and the superseded document it leaves behind
    # still points at its own key — a shared key would hand it the new bytes
    # (B7-02). A refresh moves its file row to the new key instead.
    s3_key = (
        f"permits/{permit.client_id}/{permit.vehicle_id}/{permit.id}"
        f"/{uuid4().hex}/{filename}"
    )

    existing = (
        await current_permit_document(
            db,
            client_id=permit.client_id,
            vehicle_id=permit.vehicle_id,
            permit_type=str(permit.permit_type),
        )
        if refresh_current
        else None
    )

    s3_service = get_s3_service()
    s3_service.upload_file(
        file_content=document_bytes,
        object_name=s3_key,
        content_type=content_type,
    )

    if existing is not None:
        doc_file = await _file_to_refresh(db, existing)
        if doc_file is None:
            # Appending next to an operator's own file: only claim primary if
            # the document has none, so it never carries two primaries.
            has_primary = (
                await db.execute(
                    select(EntityDocumentFile.id)
                    .where(EntityDocumentFile.document_id == existing.id)
                    .where(EntityDocumentFile.is_primary.is_(True))
                    .limit(1)
                )
            ).first() is not None
            doc_file = EntityDocumentFile(
                document_id=existing.id, is_primary=not has_primary
            )
        doc_file.filename = filename
        doc_file.mime_type = content_type
        doc_file.size_bytes = len(document_bytes)
        doc_file.s3_key = s3_key
        doc_file.uploaded_at = datetime.now(UTC)
        await doc_file.save(db)

        # A vehicle can still hold older live copies from before this path
        # existed; collapse them so the refreshed document is the only one.
        await supersede_existing_permit_documents(
            db,
            client_id=permit.client_id,
            vehicle_id=permit.vehicle_id,
            permit_type=str(permit.permit_type),
            exclude_document_id=existing.id,
        )

        permit.document_id = existing.id
        await permit.save(db)

        logger.info(
            "permit_document_refreshed",
            permit_id=permit.id,
            document_id=existing.id,
            s3_key=s3_key,
        )
        return existing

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
