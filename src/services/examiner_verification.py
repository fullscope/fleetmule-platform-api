"""Verify a medical card's examiner against the FMCSA National Registry.

Orchestration shared by the manual endpoint
(``POST .../documents/{id}/examiner-verification``) and, later, the automatic
Celery path. The registry client lives in ``fleetmule_core.integrations.nrcme``
and the persistence rules in core's ``medical_examiner_verification_service``;
this module decides *when* to look up, persists the answer, and files the
combined verification PDF as the driver's "FMCSA National Registry" document.

Registry failures (``NrcmeError``) propagate before any verification row or PDF
is written, so a failed lookup is never recorded as "not found". A write-back
correction of the card's number is the exception: it is committed before the
lookup and stays when the lookup fails.

The row and its PDF are flushed, then committed together just before the
driver's examiner alert is synced (see ``_after_persist``); the caller commits
anything further and then dispatches the compliance rescan.
"""

from __future__ import annotations

import asyncio
import copy as copy_module
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from typing import Any

import structlog
from fleetmule_core.constants.required_documents import (
    FMCSA_NATIONAL_REGISTRY_DOC_TYPE,
    normalize_doc_type,
)
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.medical_examiner_verification import (
    ExaminerVerificationSource,
    MedicalExaminerVerificationRecord,
)
from fleetmule_core.models.user import User
from fleetmule_core.services import medical_examiner_verification_service as store
from fleetmule_core.services.docs.pdf.examiner_verification_pdf import (
    SourceFile,
    render_examiner_verification_pdf,
)
from fleetmule_core.services.screening_report_service import attach_screening_report
from sqlalchemy import exists, func, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import col, select

from src.services import nrcme as nrcme_service

logger = structlog.get_logger(__name__)


class ExaminerVerificationNotApplicable(ValueError):
    """The document cannot be verified (not a medical card, or no number)."""


NEEDS_REVIEW_DETAIL = (
    "The National Registry number on this card couldn't be read clearly. "
    "Check the card and enter it below."
)


def _registry_number_needs_review(document: EntityDocument) -> bool:
    """Core's ``registry_number_needs_review``; ``False`` on a core without it.

    Pin-window guard: the module exists at the pin, so the attribute decides.
    Delete once the pin carries NRCME-CORR-01.
    """
    check = getattr(store, "registry_number_needs_review", None)
    return bool(check(document)) if check is not None else False


def _registry_number_correction() -> Callable[..., Awaitable[Any]] | None:
    """Core's ``correct_registry_number``, or ``None`` on a core without it.

    Without it an override stays one-shot (today's behaviour). Delete once the
    pin carries NRCME-CORR-01.
    """
    return getattr(store, "correct_registry_number", None)


def capsolver_configured() -> bool:
    """Whether a lookup could obtain a registry token at all."""
    return bool(nrcme_service._capsolver_api_key())


def should_auto_verify(document: EntityDocument, *, log: bool = False) -> bool:
    """A medical card with a readable 10-digit registry number, and a CapSolver key.

    Without a key every lookup would fail with ``NrcmeAuthError``, so the
    dispatch is skipped (logged once per call when ``log`` is set).
    """
    if not store.is_medical_card_document(document):
        return False
    if store.extracted_registry_number(document) is None:
        return False
    if _registry_number_needs_review(document):
        if log:
            logger.info(
                "examiner_auto_verify_skipped_needs_review",
                document_id=document.id,
            )
        return False
    if not capsolver_configured():
        if log:
            logger.info(
                "examiner_auto_verify_skipped_no_capsolver_key",
                document_id=document.id,
            )
        return False
    return True


def dispatch_examiner_verification(
    document: EntityDocument, *, source: str, off_request: bool
) -> bool:
    """Queue ``verify_medical_card_examiner`` for ``document`` if it qualifies.

    From a request handler (``off_request=True``) the enqueue goes through
    ``dispatch_off_request`` so a slow broker never holds the response; inside
    a worker it is a plain ``.delay``. A broker failure is logged and never
    raised. Returns whether a dispatch was attempted.
    """
    try:
        if not should_auto_verify(document, log=True):
            return False
        from src.workers.tasks.examiner_verification import (
            verify_medical_card_examiner,
        )

        args = (document.id, document.client_id, source)
        if off_request:
            from src.utils.broker_dispatch import dispatch_off_request

            dispatch_off_request(
                "examiner_verification", verify_medical_card_examiner.delay, *args
            )
        else:
            verify_medical_card_examiner.delay(*args)
        return True
    except Exception:
        logger.warning(
            "examiner_verification_dispatch_failed",
            document_id=getattr(document, "id", None),
            exc_info=True,
        )
        return False


def _person_name(first: str | None, last: str | None) -> str:
    return f"{first or ''} {last or ''}".strip()


async def _load_with_files(db: AsyncSession, document_id: int) -> EntityDocument | None:
    result = await db.exec(
        select(EntityDocument)
        .where(EntityDocument.id == document_id)
        .options(selectinload(EntityDocument.files))
    )
    return result.first()


async def _source_files(document: EntityDocument) -> list[SourceFile]:
    """The card's stored files, primary first, downloaded off the event loop."""
    from fleetmule_core.integrations.s3 import get_s3_service

    s3 = get_s3_service()
    files = sorted(document.files, key=lambda f: (not f.is_primary, f.id or 0))
    out: list[SourceFile] = []
    for f in files:
        content = await asyncio.to_thread(s3.download_file, f.s3_key)
        out.append(
            SourceFile(content=content, mime_type=f.mime_type, filename=f.filename)
        )
    return out


def _pdf_filename(row: MedicalExaminerVerificationRecord) -> str:
    """Unique per filing: the S3 key is built from the filename, and two
    checks of one number on one day (one of them on a since-rejected document)
    must not overwrite each other's object. The row id says which check; the
    random suffix covers re-checks of the same row.
    """
    return (
        f"fmcsa-national-registry-{row.registry_number}-{row.checked_at:%Y%m%d}"
        f"-{row.id}-{uuid.uuid4().hex[:8]}.pdf"
    )


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _is_reusable(
    document: EntityDocument,
    *,
    client_id: int,
    driver_id: int,
    entity_type: EntityType,
) -> bool:
    return (
        document.client_id == client_id
        and document.entity_type == entity_type
        and document.entity_id == driver_id
        and document.status != DocumentStatus.rejected
        and normalize_doc_type(document.document_type or "")
        == normalize_doc_type(FMCSA_NATIONAL_REGISTRY_DOC_TYPE)
    )


async def _driver_registry_document(
    db: AsyncSession, client_id: int, driver_id: int, entity_type: EntityType
) -> EntityDocument | None:
    """The driver's registry document that *we* filed and that is still usable.

    A hand-uploaded document in the same slot (no verification points at it) or
    a rejected one is never reused: the PDF would land where the checklist does
    not count it.
    """
    slot = " ".join(FMCSA_NATIONAL_REGISTRY_DOC_TYPE.lower().split())
    filed_by_us = exists().where(
        col(MedicalExaminerVerificationRecord.generated_document_id)
        == col(EntityDocument.id)
    )
    result = await db.exec(
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client_id,
            EntityDocument.entity_type == entity_type,
            EntityDocument.entity_id == driver_id,
            func.lower(func.trim(EntityDocument.document_type)) == slot,
            col(EntityDocument.status) != DocumentStatus.rejected,
            filed_by_us,
        )
        .order_by(col(EntityDocument.id).desc())
        .options(selectinload(EntityDocument.files))
    )
    return result.first()


async def _file_pdf(
    db: AsyncSession,
    *,
    client_id: int,
    driver: Driver,
    row: MedicalExaminerVerificationRecord,
    pdf: bytes,
    filename: str,
    checked_at: datetime,
    user: User | None,
    entity_type: EntityType = EntityType.driver,
) -> None:
    """File ``pdf`` on the row's generated document, or create it.

    A re-check adds a new primary file to the existing document (history kept)
    rather than creating a second "FMCSA National Registry" document.
    """
    uploaded_by = str(user.id) if user else None
    existing = (
        await _load_with_files(db, row.generated_document_id)
        if row.generated_document_id
        else None
    )
    if existing is not None and not _is_reusable(
        existing, client_id=client_id, driver_id=driver.id, entity_type=entity_type
    ):
        existing = None
    if existing is None:
        # A different (number, exam date) check of the same driver's card joins
        # the document already filed for that driver: one slot, one document.
        existing = await _driver_registry_document(
            db, client_id, driver.id, entity_type
        )
    if existing is not None:
        from fleetmule_core.integrations.s3 import get_s3_service

        s3_key = (
            f"clients/{client_id}/drivers/{driver.id}/"
            f"{FMCSA_NATIONAL_REGISTRY_DOC_TYPE}/{filename}"
        )
        await asyncio.to_thread(
            get_s3_service().upload_file, pdf, s3_key, "application/pdf"
        )
        # Demote in SQL (``existing.files`` can be stale within one session) and
        # keep the loaded list current so the next re-check sees this file.
        await db.execute(
            update(EntityDocumentFile)
            .where(col(EntityDocumentFile.document_id) == existing.id)
            .values(is_primary=False)
        )
        new_file = EntityDocumentFile(
            document_id=existing.id,
            s3_key=s3_key,
            filename=filename,
            mime_type="application/pdf",
            size_bytes=len(pdf),
            is_primary=True,
            uploaded_at=checked_at,
            uploaded_by_id=uploaded_by,
        )
        for f in existing.files:
            f.is_primary = False
        existing.files.append(new_file)
        db.add(new_file)
        # The slot is satisfied again by this check: undo an expiry and drop
        # any expiry date (a registry verification does not expire).
        existing.status = DocumentStatus.valid
        existing.reviewed_at = checked_at
        existing.reviewed_by_id = uploaded_by
        existing.expiry_date = None
        db.add(existing)
        row.generated_document_id = existing.id
        db.add(row)
        await db.flush()
        return

    _, doc_id = await attach_screening_report(
        db,
        driver,
        pdf,
        document_type=FMCSA_NATIONAL_REGISTRY_DOC_TYPE,
        filename=filename,
        uploaded_by_id=uploaded_by,
        entity_type=entity_type,
    )
    row.generated_document_id = doc_id
    db.add(row)
    await db.flush()


async def _after_persist(
    db: AsyncSession, row: MedicalExaminerVerificationRecord
) -> None:
    """Raise or clear the driver's examiner alert and task at once.

    Reads the driver's *latest* persisted check (this row may be a stale one),
    so a bad result alerts immediately instead of at the nightly scan and a
    later ``verified`` one resolves it.

    The check is committed first and the sync runs outside a savepoint: core's
    alert path audits through ``audit_service.record``, which commits, and a
    commit inside ``begin_nested`` invalidates it. Committing first also means
    a failure here (logged, then rolled back) never costs the verification
    that was just stored. After a failed sync the session is rolled back and
    ``row`` refreshed, so callers can still read it.
    """
    from fleetmule_core.services import compliance_service

    driver_id, client_id = row.driver_id, row.client_id
    try:
        await db.commit()
        driver = await Driver.find(db, driver_id)
        if driver is None or driver.client_id != client_id:
            return
        latest = await store.latest_for_driver_ids(
            db, client_id=client_id, driver_ids=[driver_id]
        )
        await compliance_service.sync_examiner_alert(
            db, client_id=client_id, driver=driver, record=latest.get(driver_id)
        )
    except Exception:
        logger.warning(
            "examiner_alert_sync_failed",
            client_id=client_id,
            driver_id=driver_id,
            exc_info=True,
        )
        await db.rollback()
        await db.refresh(row)


async def _build_and_file_pdf(
    db: AsyncSession,
    *,
    client,
    document: EntityDocument,
    driver: Driver,
    row: MedicalExaminerVerificationRecord,
    user: User | None,
) -> None:
    source = await _load_with_files(db, document.id)
    source_files = await _source_files(source) if source is not None else []
    pdf = await render_examiner_verification_pdf(
        record=store.to_read(row),
        carrier_name=client.name,
        driver_name=_person_name(driver.first_name, driver.last_name),
        source_files=source_files,
        checked_by_name=_person_name(user.first_name, user.last_name) if user else None,
    )
    await _file_pdf(
        db,
        client_id=client.id,
        driver=driver,
        row=row,
        pdf=pdf,
        filename=_pdf_filename(row),
        checked_at=row.checked_at,
        user=user,
        entity_type=document.entity_type,
    )


async def verify_document_examiner(
    db: AsyncSession,
    *,
    client,
    document: EntityDocument,
    source: ExaminerVerificationSource,
    user: User | None,
    force_lookup: bool,
    registry_number: str | None = None,
    exam_date: date | None = None,
) -> MedicalExaminerVerificationRecord:
    """Look the card's examiner up, persist the result and file the PDF.

    A typed number or exam date that differs from the card's reading (or that
    confirms a reading flagged for review) is first written back onto the card
    through core's ``correct_registry_number``, which commits before the
    lookup.

    Raises ``ExaminerVerificationNotApplicable`` (422), core's
    ``NrcmeInvalidRegistryNumberError`` (422) or another ``NrcmeError`` (502: no
    verification row or PDF is persisted, but a write-back correction is
    already committed).
    """
    if document.client_id != client.id:
        raise ExaminerVerificationNotApplicable(
            "The medical card does not belong to this carrier."
        )
    if not store.is_medical_card_document(document):
        raise ExaminerVerificationNotApplicable(
            "Only a driver's or candidate's medical card can be verified."
        )
    # Read before any write: the correction commits and refreshes the card.
    needs_review = _registry_number_needs_review(document)
    reading = store.extracted_registry_number(document)
    typed = _normalize_override(registry_number) if registry_number else None
    number = typed or reading
    if not number:
        raise ExaminerVerificationNotApplicable(
            "No National Registry number was read from this medical card. "
            "Enter the 10-digit number to check it."
        )
    if typed is None and needs_review:
        raise ExaminerVerificationNotApplicable(NEEDS_REVIEW_DETAIL)

    correct = _registry_number_correction()
    if correct is not None and user is not None:
        date_differs = exam_date is not None and exam_date != store.extracted_exam_date(
            document
        )
        if (
            (typed is not None and typed != reading)
            or date_differs
            or (typed is not None and needs_review)
        ):
            # A card not attached to a driver is a 422 that writes nothing.
            attached = await Driver.find(db, document.entity_id)
            if attached is None or attached.client_id != client.id:
                raise ExaminerVerificationNotApplicable(
                    "The medical card is not attached to a driver or candidate."
                )
            # Commits: the correction stands even if the lookup then fails.
            document = await correct(
                db,
                document=document,
                registry_number=number,
                exam_date=exam_date,
                actor=user,
            )
    when = exam_date or store.extracted_exam_date(document)

    if not force_lookup:
        existing = await store.find_for_key(
            db, document_id=document.id, registry_number=number, exam_date=when
        )
        if existing is not None:
            return existing
        # The same card scanned again files a new document (a new key); the
        # driver's earlier check of that number and date still stands, so it
        # is copied onto this document: no lookup, no new PDF.
        earlier = await stored_driver_check(
            db,
            client_id=client.id,
            driver_id=document.entity_id,
            registry_number=number,
            exam_date=when,
        )
        if earlier is not None:
            return await _copy_check(db, earlier, document)

    driver = await Driver.find(db, document.entity_id)
    if driver is None or driver.client_id != client.id:
        raise ExaminerVerificationNotApplicable(
            "The medical card is not attached to a driver or candidate."
        )

    lookup = await nrcme_service.verify_examiner(number, exam_date=when)

    row, _created = await store.upsert_from_lookup(
        db,
        document=document,
        driver_id=driver.id,
        lookup=lookup,
        exam_date=when,
        source=source,
        checked_by_user_id=user.id if user else None,
    )

    # A stale lookup (a newer check already stored) leaves the row untouched:
    # nothing new to file.
    stale = lookup.checked_at is not None and _aware(row.checked_at) != _aware(
        lookup.checked_at
    )
    # Read before the savepoint: its rollback expires the ORM objects.
    row_id = row.id
    document_id = document.id
    if not stale:
        try:
            async with db.begin_nested():
                await _build_and_file_pdf(
                    db,
                    client=client,
                    document=document,
                    driver=driver,
                    row=row,
                    user=user,
                )
        except Exception as exc:
            logger.warning(
                "examiner_verification_pdf_failed",
                document_id=document_id,
                verification_id=row_id,
                error=type(exc).__name__,
            )
            await db.refresh(row)
    await db.flush()
    # Last, so the row and its PDF are committed together and a failing alert
    # sync can lose neither.
    await _after_persist(db, row)
    return row


async def _copy_check(
    db: AsyncSession,
    source_row: MedicalExaminerVerificationRecord,
    document: EntityDocument,
) -> MedicalExaminerVerificationRecord:
    """The earlier check as this document's own row, committed with the alert sync."""
    copy = MedicalExaminerVerificationRecord(
        client_id=source_row.client_id,
        document_id=document.id,
        driver_id=source_row.driver_id,
        registry_number=source_row.registry_number,
        exam_date=source_row.exam_date,
        found=source_row.found,
        status=source_row.status,
        certified_on_date=source_row.certified_on_date,
        examiner_snapshot=copy_module.deepcopy(source_row.examiner_snapshot),
        checked_at=source_row.checked_at,
        checked_by_user_id=source_row.checked_by_user_id,
        source=source_row.source,
        generated_document_id=source_row.generated_document_id,
    )
    document_id = document.id
    number, when = source_row.registry_number, source_row.exam_date
    try:
        async with db.begin_nested():
            db.add(copy)
            await db.flush()
    except IntegrityError:
        # Lost a race to another writer of the same key: theirs stands.
        winner = await store.find_for_key(
            db, document_id=document_id, registry_number=number, exam_date=when
        )
        if winner is None:
            raise
        return winner
    await _after_persist(db, copy)
    return copy


async def stored_driver_check(
    db: AsyncSession,
    *,
    client_id: int,
    driver_id: int,
    registry_number: str,
    exam_date: date | None,
) -> MedicalExaminerVerificationRecord | None:
    """A stored check of this number and exam date from any of the driver's cards.

    Checks of rejected cards are never the source.
    """
    result = await db.exec(
        select(MedicalExaminerVerificationRecord)
        .join(
            EntityDocument,
            col(EntityDocument.id)
            == col(MedicalExaminerVerificationRecord.document_id),
        )
        .where(
            col(EntityDocument.status) != DocumentStatus.rejected,
            MedicalExaminerVerificationRecord.client_id == client_id,
            MedicalExaminerVerificationRecord.driver_id == driver_id,
            MedicalExaminerVerificationRecord.registry_number == registry_number,
            (
                col(MedicalExaminerVerificationRecord.exam_date).is_(None)
                if exam_date is None
                else MedicalExaminerVerificationRecord.exam_date == exam_date
            ),
        )
        .order_by(col(MedicalExaminerVerificationRecord.id).desc())
    )
    return result.first()


def _normalize_override(value: str) -> str:
    """Validate/normalise an override; raises ``NrcmeInvalidRegistryNumberError``."""
    from fleetmule_core.integrations.nrcme.client import normalize_registry_number

    return normalize_registry_number(value)


async def attach_examiner_verification(
    db: AsyncSession, *, client_id: int, documents: list
) -> list:
    """``EntityDocumentRead`` for each document, with the latest verification.

    One batched query for the whole response (none when no document could carry
    one). Only medical cards and the generated "FMCSA National Registry"
    document can match; everything else keeps ``examiner_verification = None``.
    Accepts ORM rows or already-built reads (global documents).
    """
    from fleetmule_core.schemas.document import EntityDocumentRead

    reads = [
        d if isinstance(d, EntityDocumentRead) else EntityDocumentRead.model_validate(d)
        for d in documents
    ]
    registry_type = normalize_doc_type(FMCSA_NATIONAL_REGISTRY_DOC_TYPE)
    candidates = [
        d.id
        for d in documents
        if d.client_id == client_id
        and (
            store.is_medical_card_document(d)
            or normalize_doc_type(d.document_type or "") == registry_type
        )
    ]
    if not candidates:
        return reads
    latest = await store.latest_for_document_ids(
        db, client_id=client_id, document_ids=candidates
    )
    for read in reads:
        row = latest.get(read.id)
        if row is not None and not read.is_global:
            read.examiner_verification = store.to_read(row)
    return reads
