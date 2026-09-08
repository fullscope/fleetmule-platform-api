"""Pull a message's files onto the incident the claim was opened from.

The PDF stapled to a claim notice *is* the claim notice. Leaving it in the
inbox while the structured record lives in FleetMule would mean every operator
working the claim has to go find the original, which is most of the friction
the Unified Inbox is meant to remove.

The byte-fetching itself is already solved for the task pipeline in
``unifiedchat_service/conversation/attachment_ingest``; this reuses those
fetchers and writes ``IncidentAttachment`` rows instead of ``TaskAttachment``
ones. Failures are swallowed per file: a claim that exists without its PDF is a
minor annoyance, a claim that failed to be created because one download 404'd is
a missed deadline.

Where the bytes come from depends on the channel, and one channel needs no
download at all: MMS media is copied into our own bucket by the SMS ingest
before the message is ever persisted, so the file already has an ``s3_key`` and
lands on the incident as a server-side copy — no provider round-trip, no bytes
through this process.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import structlog
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.incident import IncidentAttachment, IncidentAttachmentScope
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.conversation.attachment_ingest import (
    fetch_email_attachment_bytes,
    fetch_telegram_file_bytes,
)
from src.utils.filename import sanitize_filename

logger = structlog.get_logger(__name__)

__all__ = ["attach_message_files_to_incident", "message_attachment_names"]

_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # matches the task ingest path
#: Cap per message, so a 40-file thread dump cannot stall a claim intake.
_MAX_FILES_PER_MESSAGE = 10

#: Channels whose files are fetched from the provider. Everything else is
#: expected to have been persisted to our bucket at ingest, and is copied.
_PROVIDER_FETCH_CHANNELS = ("email", "telegram")


@dataclass(frozen=True)
class _FileRef:
    """One file on a message, however its channel happens to reference it."""

    ref: str
    filename: str
    #: Set when the file already lives in our bucket (MMS media). Its presence
    #: is what makes the copy path possible.
    s3_key: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None


def _attachment_refs(message: UcMessage) -> list[_FileRef]:
    """Return one ``_FileRef`` per file on the message.

    Handles every shape the channels produce: multi-attachment email
    (``attachment_id``), Telegram albums (``telegram_file_id`` per item), a
    single-file Telegram message (top-level ``telegram_file_id``), and MMS media
    (``s3_key``, already in our bucket).
    """
    attrs = message.content_attributes or {}
    refs: list[_FileRef] = []
    for att in attrs.get("attachments") or []:
        s3_key = att.get("s3_key")
        ref = att.get("attachment_id") or att.get("telegram_file_id") or s3_key
        if not ref:
            continue
        refs.append(
            _FileRef(
                ref=str(ref),
                filename=str(
                    att.get("filename") or att.get("file_name") or "attachment"
                ),
                s3_key=str(s3_key) if s3_key else None,
                mime_type=att.get("mime_type") or att.get("content_type"),
                size_bytes=_as_int(att.get("size") or att.get("file_size")),
            )
        )
    top_level = attrs.get("telegram_file_id")
    if top_level:
        refs.append(
            _FileRef(
                ref=str(top_level),
                filename=str(attrs.get("file_name") or "attachment"),
                mime_type=attrs.get("mime_type"),
            )
        )
    return refs[:_MAX_FILES_PER_MESSAGE]


def _as_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def message_attachment_names(message: UcMessage) -> list[str]:
    """Filenames on a message — evidence the classifier reads without opening."""
    return [ref.filename for ref in _attachment_refs(message)]


async def attach_message_files_to_incident(
    db: AsyncSession,
    *,
    incident_id: int,
    carrier_id: int,
    message: UcMessage,
) -> int:
    """Download every file on *message* and attach it to the incident.

    Returns how many files were attached. Never raises.
    """
    refs = _attachment_refs(message)
    if not refs:
        return 0

    channel = (message.channel_type or "").lower()

    attached = 0
    for file_ref in refs:
        # SAVEPOINT per file, so "swallowed per file" holds for database errors
        # too. Without it a failed flush here leaves the session in
        # InFailedSqlTransaction and the claim intake this is part of — the
        # thing the module docstring says matters more than the PDF — fails on
        # its next statement.
        try:
            async with db.begin_nested():
                if channel in _PROVIDER_FETCH_CHANNELS:
                    row = await _attach_from_provider(
                        db,
                        incident_id=incident_id,
                        carrier_id=carrier_id,
                        message=message,
                        channel=channel,
                        file_ref=file_ref,
                    )
                elif file_ref.s3_key:
                    row = _attach_from_bucket(
                        incident_id=incident_id,
                        carrier_id=carrier_id,
                        file_ref=file_ref,
                    )
                else:
                    # A channel we have no fetcher for and a file we do not
                    # already hold — a call recording, which lives behind the
                    # telephony provider's own authenticated URL. Nothing to
                    # attach.
                    continue

                if row is None:
                    continue
                db.add(row)
                await db.flush()
            attached += 1
        except Exception:
            logger.warning(
                "claim_attachment_ingest_failed",
                incident_id=incident_id,
                message_id=message.id,
                attachment_ref=file_ref.ref,
                exc_info=True,
            )

    if attached:
        logger.info(
            "claim_attachments_ingested",
            incident_id=incident_id,
            message_id=message.id,
            attached=attached,
        )
    return attached


async def _attach_from_provider(
    db: AsyncSession,
    *,
    incident_id: int,
    carrier_id: int,
    message: UcMessage,
    channel: str,
    file_ref: _FileRef,
) -> IncidentAttachment | None:
    """Download a file from the channel's provider and upload it to the incident."""
    if channel == "telegram":
        content, mime, filename = await fetch_telegram_file_bytes(
            db, message, file_ref.ref
        )
    else:
        content, mime, filename = await fetch_email_attachment_bytes(
            db, message, file_ref.ref
        )

    if len(content) > _MAX_ATTACHMENT_BYTES:
        logger.warning(
            "claim_attachment_too_large",
            incident_id=incident_id,
            message_id=message.id,
            size_bytes=len(content),
        )
        return None

    safe_name = sanitize_filename(filename)
    dest_key = _incident_key(carrier_id, incident_id, safe_name)
    if not get_s3_service().upload_file(content, dest_key, mime):
        logger.error(
            "claim_attachment_upload_failed", incident_id=incident_id, s3_key=dest_key
        )
        return None

    return _row(incident_id, dest_key, safe_name, mime, len(content))


def _attach_from_bucket(
    *,
    incident_id: int,
    carrier_id: int,
    file_ref: _FileRef,
) -> IncidentAttachment | None:
    """Copy a file we already hold into the incident's own prefix.

    The incident keeps its own copy rather than pointing at the message's key,
    because the two have different lifetimes: message media is subject to the
    conversation's retention, and a claim's evidence must outlive the thread it
    arrived on.
    """
    safe_name = sanitize_filename(file_ref.filename)
    dest_key = _incident_key(carrier_id, incident_id, safe_name)
    if not get_s3_service().copy_object(file_ref.s3_key, dest_key):
        logger.error(
            "claim_attachment_copy_failed",
            incident_id=incident_id,
            source_key=file_ref.s3_key,
            s3_key=dest_key,
        )
        return None

    return _row(
        incident_id, dest_key, safe_name, file_ref.mime_type, file_ref.size_bytes
    )


def _incident_key(carrier_id: int, incident_id: int, safe_name: str) -> str:
    uid = uuid.uuid4().hex[:12]
    return (
        f"clients/{carrier_id}/incidents/{incident_id}/attachments/"
        f"{IncidentAttachmentScope.incident.value}/{uid}/{safe_name}"
    )


def _row(
    incident_id: int,
    s3_key: str,
    filename: str,
    mime: str | None,
    size_bytes: int | None,
) -> IncidentAttachment:
    return IncidentAttachment(
        incident_id=incident_id,
        scope=IncidentAttachmentScope.incident,
        s3_key=s3_key,
        filename=filename,
        mime_type=mime,
        size_bytes=size_bytes,
        description="Attached automatically from the source message.",
        uploaded_by_id=None,
    )
