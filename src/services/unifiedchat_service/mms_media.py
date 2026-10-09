"""Provider-agnostic S3 storage for MMS media (Twilio + RingCentral).

Neutral parent module: the per-provider media modules (``sms/media.py`` for
Twilio and ``ringcentral_sms/media.py`` for RingCentral) each own their
provider-specific *download* (Twilio Basic auth vs RingCentral bearer token)
but share the storage half — S3 key layout, upload, presign, and the
attachment-metadata shape — through the helpers here.

The metadata shape written to ``content_attributes.attachments`` is understood
by both the frontend renderer and the ``/attachments/sms`` proxy (which serves
the stored object by ``s3_key``).
"""

from __future__ import annotations

import mimetypes
import uuid

import structlog
from fastapi import HTTPException, UploadFile, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.uc_message import ContentType

from src.utils.filename import sanitize_filename
from src.utils.filenames import is_inline_unsafe, storage_headers

logger = structlog.get_logger(__name__)


async def read_outbound_mms_files(
    files: list[UploadFile], *, max_total_bytes: int, limit_label: str
) -> list[bytes]:
    """Read ``files`` for one outbound MMS, or 413 once they pass the cap.

    Refused before anything is stored or sent: a provider accepts an oversized
    request and only then fails the message, which would sit in the thread as
    sent. Reading stops at the file that crosses the cap, so a refusal holds at
    most that one file past it.
    """
    contents: list[bytes] = []
    total = 0
    for f in files:
        content = await f.read()
        total += len(content)
        if total > max_total_bytes:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                f"MMS attachments exceed the {limit_label} total limit",
            )
        contents.append(content)
    return contents


def guess_mms_filename(mime: str, idx: int = 0) -> str:
    """Best-effort filename for provider media that arrives without one."""
    ext = mimetypes.guess_extension((mime or "").split(";")[0].strip()) or ".bin"
    return f"mms_{idx}{ext}"


def mms_content_type(mime_type: str) -> str:
    """Map a MIME type to the message ContentType for the rendered bubble."""
    mime_type = mime_type or ""
    if mime_type.startswith("image/"):
        return ContentType.image
    if mime_type.startswith("audio/"):
        return ContentType.audio
    if mime_type.startswith("video/"):
        return ContentType.video
    return ContentType.file


def _s3_key(
    carrier_id: int | None,
    inbox_id: int,
    direction: str,
    attachment_id: str,
    filename: str,
) -> str:
    scope = carrier_id if carrier_id is not None else "platform"
    return (
        f"clients/{scope}/unifiedchat/inbox/{inbox_id}/{direction}/"
        f"{attachment_id}/{sanitize_filename(filename)}"
    )


def build_attachment_meta(
    *, attachment_id: str, s3_key: str, mime: str, filename: str, size: int
) -> dict:
    """Attachment metadata shape shared by the frontend + /attachments/sms proxy.

    Duplicate keys (``content_type``/``mime_type``, ``filename``/``file_name``,
    ``size``/``file_size``) keep the record compatible with both the email
    attachment reader and the multi-file renderer without special-casing SMS.
    """
    return {
        "attachment_id": attachment_id,
        "s3_key": s3_key,
        "content_type": mime,
        "mime_type": mime,
        "filename": filename,
        "file_name": filename,
        "size": size,
        "file_size": size,
    }


def store_mms_bytes(
    *,
    carrier_id: int | None,
    inbox_id: int,
    direction: str,
    content: bytes,
    mime: str,
    filename: str | None = None,
    idx: int = 0,
) -> dict | None:
    """Upload media bytes to S3 and return attachment metadata (or ``None``).

    ``direction`` is ``"received"`` (inbound) or ``"sent"`` (outbound).
    """
    mime = mime or "application/octet-stream"
    attachment_id = uuid.uuid4().hex
    safe_name = sanitize_filename(filename or guess_mms_filename(mime, idx))
    s3_key = _s3_key(carrier_id, inbox_id, direction, attachment_id, safe_name)

    # Markup is stored inert — ``presign_mms_download`` mints inline URLs,
    # and an inbound .html attachment must not become a live page.
    storage_type, storage_disposition = storage_headers(mime)
    if not get_s3_service().upload_file(
        content, s3_key, storage_type, content_disposition=storage_disposition
    ):
        logger.error("mms_media_s3_upload_failed", s3_key=s3_key)
        return None

    return build_attachment_meta(
        attachment_id=attachment_id,
        s3_key=s3_key,
        mime=mime,
        filename=safe_name,
        size=len(content),
    )


def presign_mms_download(
    s3_key: str, filename: str, mime: str, expiration: int = 3600
) -> str | None:
    """Short-lived public GET URL for a provider (e.g. Twilio) to fetch media."""
    # An inline presign overrides the headers stored on the object, so markup
    # has to be downgraded here as well as at upload time.
    return get_s3_service().get_presigned_download_url(
        s3_key,
        expiration=expiration,
        filename=filename,
        content_type=mime,
        disposition="attachment" if is_inline_unsafe(mime) else "inline",
    )
