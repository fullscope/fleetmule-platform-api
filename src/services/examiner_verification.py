"""Verify a medical card's examiner against the FMCSA National Registry.

Orchestration shared by the manual endpoint
(``POST .../documents/{id}/examiner-verification``) and, later, the automatic
Celery path. The registry client lives in ``fleetmule_core.integrations.nrcme``
and the persistence rules in core's ``medical_examiner_verification_service``;
this module decides *when* to look up, persists the answer, and files the
combined verification PDF as the driver's "FMCSA National Registry" document.

Registry failures (``NrcmeError``) propagate before anything is written, so a
failed lookup is never recorded as "not found".

Writes flush and never commit; the caller commits and then dispatches the
compliance rescan.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime

import structlog
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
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
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlmodel import col, select

from src.services import nrcme as nrcme_service

logger = structlog.get_logger(__name__)

#: The required-document slot this PDF satisfies. Must match
#: ``fleetmule_core.constants.required_documents`` exactly.
FMCSA_NATIONAL_REGISTRY_DOC_TYPE = "FMCSA National Registry"


class ExaminerVerificationNotApplicable(ValueError):
    """The document cannot be verified (not a medical card, or no number)."""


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
    return f"fmcsa-national-registry-{row.registry_number}-{row.checked_at:%Y%m%d}.pdf"


async def _driver_registry_document(
    db: AsyncSession, client_id: int, driver_id: int
) -> EntityDocument | None:
    result = await db.exec(
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client_id,
            EntityDocument.entity_id == driver_id,
            EntityDocument.document_type == FMCSA_NATIONAL_REGISTRY_DOC_TYPE,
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
    if existing is None or existing.client_id != client_id:
        # A different (number, exam date) check of the same driver's card joins
        # the document already filed for that driver: one slot, one document.
        existing = await _driver_registry_document(db, client_id, driver.id)
    if existing is not None and existing.client_id == client_id:
        from fleetmule_core.integrations.s3 import get_s3_service

        if any(f.filename == filename for f in existing.files):
            filename = filename.removesuffix(".pdf") + f"-{checked_at:%H%M%S}.pdf"
        s3_key = (
            f"clients/{client_id}/drivers/{driver.id}/"
            f"{FMCSA_NATIONAL_REGISTRY_DOC_TYPE}/{filename}"
        )
        await asyncio.to_thread(
            get_s3_service().upload_file, pdf, s3_key, "application/pdf"
        )
        for f in existing.files:
            if f.is_primary:
                f.is_primary = False
                db.add(f)
        db.add(
            EntityDocumentFile(
                document_id=existing.id,
                s3_key=s3_key,
                filename=filename,
                mime_type="application/pdf",
                size_bytes=len(pdf),
                is_primary=True,
                uploaded_at=checked_at,
                uploaded_by_id=uploaded_by,
            )
        )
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
    )
    row.generated_document_id = doc_id
    db.add(row)
    await db.flush()


async def _after_persist(
    db: AsyncSession, row: MedicalExaminerVerificationRecord
) -> None:
    """Seam for NRCME-5 (critical alert + task on a bad outcome). No-op."""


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

    Raises ``ExaminerVerificationNotApplicable`` (422), core's
    ``NrcmeInvalidRegistryNumberError`` (422) or another ``NrcmeError`` (502,
    nothing persisted).
    """
    if not store.is_medical_card_document(document):
        raise ExaminerVerificationNotApplicable(
            "Only a driver's or candidate's medical card can be verified."
        )
    number = (
        _normalize_override(registry_number)
        if registry_number
        else store.extracted_registry_number(document)
    )
    if not number:
        raise ExaminerVerificationNotApplicable(
            "No National Registry number was read from this medical card. "
            "Enter the 10-digit number to check it."
        )
    when = exam_date or store.extracted_exam_date(document)

    if not force_lookup:
        existing = await store.find_for_key(
            db, document_id=document.id, registry_number=number, exam_date=when
        )
        if existing is not None:
            return existing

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
    await _after_persist(db, row)

    try:
        async with db.begin_nested():
            await _build_and_file_pdf(
                db, client=client, document=document, driver=driver, row=row, user=user
            )
    except Exception as exc:
        logger.warning(
            "examiner_verification_pdf_failed",
            document_id=document.id,
            verification_id=row.id,
            error=type(exc).__name__,
            exc_info=True,
        )
    await db.flush()
    return row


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
    from fleetmule_core.constants.required_documents import normalize_doc_type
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
