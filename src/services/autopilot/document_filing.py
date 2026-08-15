"""File an attached document to the record it belongs to (§8, ``file_document``).

The PRD's own example of a repeated judgment call: an MVR result always goes
into that driver's qualification file. Today somebody downloads it from the
inbox, opens the driver, and re-uploads it. This does that step.

Two halves, and the split matters:

* **``link_record``** — resolve which driver or vehicle the message is about.
  This is the risky half. Filing a drug test result against the wrong driver
  puts a false positive in a DOT-inspectable file, so resolution is exact-match
  only and an ambiguous name resolves to *nothing* rather than to a best guess.
* **``file_document``** — pull the attachment onto that record as an
  ``EntityDocument`` with its file, so it shows up in the DQ file exactly as a
  hand-uploaded one would.

Both stay Tier A because both are reversible: a document filed to the wrong
driver is deleted, and nothing external has happened. But the *linking* step is
where a wrong answer is expensive to notice, which is why it fails closed.

Documents land in ``pending_review`` rather than ``valid``. Molly can put the
file in the right place; it cannot decide the driver passed their MVR.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import structlog
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.uc_message import UcMessage
from sqlalchemy import func
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.conversation.attachment_ingest import (
    fetch_email_attachment_bytes,
    fetch_telegram_file_bytes,
)
from src.utils.filename import sanitize_filename

logger = structlog.get_logger(__name__)

__all__ = [
    "DocumentFilingResult",
    "ResolvedEntity",
    "file_message_documents",
    "resolve_entity",
]

_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024
_MAX_FILES = 10

#: Classifier subtype → the ``document_type`` the DQ file uses. Anything not
#: listed falls back to a title-cased subtype, which is still better than
#: dropping the file, and a human can relabel it.
_SUBTYPE_DOCUMENT_TYPES: dict[str, str] = {
    "mvr-result": "MVR",
    "drug-test-result": "Drug Test",
    "cdl-scan": "CDL",
    "medical-card": "Medical Card",
    "clearinghouse-result": "Clearinghouse",
    "employment-verification": "Employment Verification",
    "roadside-inspection": "Roadside Inspection",
    "permit-renewal": "Permit",
    "repair-invoice": "Repair Invoice",
}


@dataclass(frozen=True)
class ResolvedEntity:
    """Which record a message is about, and how confidently we know."""

    entity_type: EntityType
    entity_id: int
    label: str


@dataclass
class DocumentFilingResult:
    entity: ResolvedEntity | None = None
    document_id: int | None = None
    filed: int = 0
    skipped_reason: str | None = None
    filenames: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────
# link_record
# ──────────────────────────────────────────────


async def resolve_entity(
    db: AsyncSession,
    *,
    carrier_id: int,
    fields: dict,
) -> ResolvedEntity | None:
    """Resolve the driver or vehicle a classified message is about.

    Fails closed on purpose. Two drivers named Marcus Webb, or a partial name,
    resolve to None — and the caller leaves the message in the triage queue —
    because a document filed against the wrong driver sits in a file a DOT
    auditor may one day read, and nothing in the system will flag it.

    Matching is case-insensitive *equality*, never ``ILIKE``. These values are
    extracted from an inbound message by an LLM, so ``%`` and ``_`` in them are
    attacker- or accident-supplied wildcards, and under ``ILIKE`` a driver_name
    of ``"% %"`` matches the whole roster — which does not fail closed, it picks
    whichever driver the two-row probe happened to return first. Equality has no
    such reading: an unmatched name resolves to nothing, as intended.
    """
    driver_name = (fields.get("driver_name") or "").strip()
    if driver_name:
        parts = driver_name.split()
        if len(parts) >= 2:
            result = await db.exec(
                select(Driver)
                .where(Driver.client_id == carrier_id)
                .where(func.lower(Driver.first_name) == parts[0].lower())
                .where(func.lower(Driver.last_name) == parts[-1].lower())
                .limit(2)
            )
            matches = list(result.all())
            if len(matches) == 1:
                driver = matches[0]
                return ResolvedEntity(
                    entity_type=EntityType.driver,
                    entity_id=driver.id,
                    label=f"{driver.first_name} {driver.last_name}".strip(),
                )
            if len(matches) > 1:
                logger.info(
                    "autopilot_document_entity_ambiguous",
                    carrier_id=carrier_id,
                    name=driver_name,
                )
                return None

    unit_number = (fields.get("unit_number") or "").strip()
    if unit_number:
        result = await db.exec(
            select(Vehicle)
            .where(Vehicle.client_id == carrier_id)
            .where(func.lower(Vehicle.unit_number) == unit_number.lower())
            .limit(2)
        )
        matches = list(result.all())
        if len(matches) == 1:
            return ResolvedEntity(
                entity_type=EntityType.vehicle,
                entity_id=matches[0].id,
                label=f"Unit {matches[0].unit_number}",
            )

    return None


# ──────────────────────────────────────────────
# file_document
# ──────────────────────────────────────────────


def _document_type_for(subtype: str) -> str:
    mapped = _SUBTYPE_DOCUMENT_TYPES.get(subtype)
    if mapped:
        return mapped
    return (subtype or "document").replace("-", " ").title()[:50]


def _attachment_refs(message: UcMessage) -> list[tuple[str, str]]:
    attrs = message.content_attributes or {}
    refs: list[tuple[str, str]] = []
    for att in attrs.get("attachments") or []:
        ref = att.get("attachment_id") or att.get("telegram_file_id")
        if ref:
            refs.append(
                (str(ref), str(att.get("filename") or att.get("file_name") or "file"))
            )
    top = attrs.get("telegram_file_id")
    if top:
        refs.append((str(top), str(attrs.get("file_name") or "file")))
    return refs[:_MAX_FILES]


async def file_message_documents(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    subtype: str,
    entity: ResolvedEntity,
    summary: str | None = None,
) -> DocumentFilingResult:
    """Attach a message's files to the resolved record as one document.

    Every file on the message becomes a file of a single ``EntityDocument`` —
    an MVR that arrives as a two-page scan is one document, not two. The
    document is created ``pending_review``: putting the file in the right place
    is a filing decision, deciding it passes is a compliance one.

    Never raises. A failed download loses one file, not the whole run.
    """
    result = DocumentFilingResult(entity=entity)

    refs = _attachment_refs(message)
    if not refs:
        result.skipped_reason = "no_attachments"
        return result

    channel = (message.channel_type or "").lower()
    if channel not in ("email", "telegram"):
        result.skipped_reason = f"unsupported_channel:{channel or 'unknown'}"
        return result

    document = EntityDocument(
        client_id=carrier_id,
        entity_type=entity.entity_type,
        entity_id=entity.entity_id,
        document_type=_document_type_for(subtype),
        status=DocumentStatus.pending_review,
        summary=summary,
        notes="Filed automatically by Molly from an inbound message.",
    )
    # add + flush, never ``.save()``: ``CRUDMixin.save`` commits, and the triage
    # workflow that calls this owns the commit. Committing the document here
    # would survive a later failure in the same run — and because the Celery
    # task retries on any exception, the retry files a second copy of the same
    # document onto the driver's DQ file.
    db.add(document)
    await db.flush()

    for index, (ref, filename) in enumerate(refs):
        # SAVEPOINT per file. The ``except`` below is what makes one bad
        # attachment lose one file instead of the run, but a *database* error
        # inside it leaves the session in InFailedSqlTransaction, where every
        # later statement — the next file, the caller's own writes — fails too.
        # The savepoint rolls back just this file's row and hands the session
        # back usable. See the per-row pattern in workers/tasks/
        # driver_scoring_sync.py.
        try:
            async with db.begin_nested():
                if channel == "telegram":
                    content, mime, real_name = await fetch_telegram_file_bytes(
                        db, message, ref
                    )
                else:
                    content, mime, real_name = await fetch_email_attachment_bytes(
                        db, message, ref
                    )

                if len(content) > _MAX_ATTACHMENT_BYTES:
                    logger.warning(
                        "autopilot_document_too_large",
                        message_id=message.id,
                        size_bytes=len(content),
                    )
                    continue

                safe_name = sanitize_filename(real_name or filename)
                uid = uuid.uuid4().hex[:12]
                s3_key = (
                    f"clients/{carrier_id}/{entity.entity_type.value}/"
                    f"{entity.entity_id}/"
                    f"{_document_type_for(subtype).replace(' ', '_').lower()}/"
                    f"{uid}/{safe_name}"
                )
                if not get_s3_service().upload_file(content, s3_key, mime):
                    logger.error(
                        "autopilot_document_upload_failed",
                        document_id=document.id,
                        s3_key=s3_key,
                    )
                    continue

                db.add(
                    EntityDocumentFile(
                        document_id=document.id,
                        s3_key=s3_key,
                        filename=safe_name,
                        mime_type=mime,
                        size_bytes=len(content),
                        is_primary=(result.filed == 0),
                        uploaded_by_id=None,
                    )
                )
            # Counted only once the savepoint has released — a row that failed
            # to flush must not show up in the caller's filed count.
            result.filed += 1
            result.filenames.append(safe_name)
        except Exception:
            logger.warning(
                "autopilot_document_ingest_failed",
                message_id=message.id,
                attachment_ref=ref,
                index=index,
                exc_info=True,
            )

    if result.filed == 0:
        # Every file failed — drop the empty shell rather than leaving a
        # document with nothing in it cluttering the driver's DQ file.
        await db.delete(document)
        await db.flush()
        result.skipped_reason = "all_downloads_failed"
        return result

    result.document_id = document.id
    logger.info(
        "autopilot_document_filed",
        carrier_id=carrier_id,
        message_id=message.id,
        document_id=document.id,
        entity_type=entity.entity_type.value,
        entity_id=entity.entity_id,
        files=result.filed,
    )
    return result
