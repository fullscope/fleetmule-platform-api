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
"""

from __future__ import annotations

import uuid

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


def _attachment_refs(message: UcMessage) -> list[tuple[str, str]]:
    """Return ``(ref, filename)`` for each file on the message.

    Handles all three shapes the channels produce: multi-attachment email
    (``attachment_id``), Telegram albums (``telegram_file_id`` per item), and a
    single-file Telegram message (top-level ``telegram_file_id``).
    """
    attrs = message.content_attributes or {}
    refs: list[tuple[str, str]] = []
    for att in attrs.get("attachments") or []:
        ref = att.get("attachment_id") or att.get("telegram_file_id")
        if ref:
            name = att.get("filename") or att.get("file_name") or "attachment"
            refs.append((str(ref), str(name)))
    top_level = attrs.get("telegram_file_id")
    if top_level:
        refs.append((str(top_level), str(attrs.get("file_name") or "attachment")))
    return refs[:_MAX_FILES_PER_MESSAGE]


def message_attachment_names(message: UcMessage) -> list[str]:
    """Filenames on a message — evidence the classifier reads without opening."""
    return [name for _ref, name in _attachment_refs(message)]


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
    if channel not in ("email", "telegram"):
        # SMS/MMS media and call recordings are already persisted to S3 by their
        # own ingest paths and are reachable from the conversation; re-uploading
        # them onto the incident would duplicate storage for no gain.
        return 0

    attached = 0
    for ref, _name in refs:
        try:
            if channel == "telegram":
                content, mime, filename = await fetch_telegram_file_bytes(
                    db, message, ref
                )
            else:
                content, mime, filename = await fetch_email_attachment_bytes(
                    db, message, ref
                )

            if len(content) > _MAX_ATTACHMENT_BYTES:
                logger.warning(
                    "claim_attachment_too_large",
                    incident_id=incident_id,
                    message_id=message.id,
                    size_bytes=len(content),
                )
                continue

            safe_name = sanitize_filename(filename)
            uid = uuid.uuid4().hex[:12]
            s3_key = (
                f"clients/{carrier_id}/incidents/{incident_id}/attachments/"
                f"{IncidentAttachmentScope.incident.value}/{uid}/{safe_name}"
            )
            if not get_s3_service().upload_file(content, s3_key, mime):
                logger.error(
                    "claim_attachment_upload_failed",
                    incident_id=incident_id,
                    s3_key=s3_key,
                )
                continue

            attachment = IncidentAttachment(
                incident_id=incident_id,
                scope=IncidentAttachmentScope.incident,
                s3_key=s3_key,
                filename=safe_name,
                mime_type=mime,
                size_bytes=len(content),
                description="Attached automatically from the source message.",
                uploaded_by_id=None,
            )
            db.add(attachment)
            await db.flush()
            attached += 1
        except Exception:
            logger.warning(
                "claim_attachment_ingest_failed",
                incident_id=incident_id,
                message_id=message.id,
                attachment_ref=ref,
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
