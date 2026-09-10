"""Download files referenced by a UnifiedChat message and attach them to a Task.

The HTTP attachment proxies in ``src/api/v1/endpoints/uc_attachments.py`` are
endpoint-shaped (they authenticate a request and return a FastAPI ``Response``).
This module provides the reusable, non-HTTP byte-fetch cores so the background
conversation-task pipeline can pull the same bytes, push them to S3, and create
``TaskAttachment`` rows.

Each fetch raises ``AttachmentFetchError`` on failure; ``attach_message_files_to_task``
swallows that so one bad file never aborts task creation.
"""

from __future__ import annotations

import uuid

import httpx
import structlog
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.task import Task
from fleetmule_core.models.task_attachment import TaskAttachment
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import get_settings
from src.utils.filename import sanitize_filename
from src.utils.filenames import storage_headers

logger = structlog.get_logger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"
_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25MB, matches the tasks upload endpoint


class AttachmentFetchError(Exception):
    """Raised when a message attachment cannot be downloaded."""


async def fetch_telegram_file_bytes(
    db: AsyncSession, message: UcMessage, file_id: str
) -> tuple[bytes, str, str]:
    """Download a Telegram file by its file_id. Returns ``(content, mime, filename)``."""
    bot_token = get_settings().unifiedchat.telegram.bot_token.get_secret_value()
    if not bot_token:
        raise AttachmentFetchError("Telegram bot not configured")

    attrs = message.content_attributes or {}
    # For album (media-group) messages, per-file metadata (cached path, mime,
    # name) lives in the matching attachments item; single-file messages keep it
    # at the top level.
    meta = attrs
    for att in attrs.get("attachments") or []:
        if att.get("telegram_file_id") == file_id:
            meta = att
            break
    file_path = meta.get("telegram_file_path")
    stored_mime = meta.get("mime_type")
    stored_name = meta.get("file_name")

    async with httpx.AsyncClient(timeout=30.0) as http:
        if not file_path:
            file_path = await _resolve_telegram_file_path(http, bot_token, file_id)

        content = await _download_telegram(http, bot_token, file_path)
        if content is None:
            # Stale cached path — re-resolve once and retry.
            file_path = await _resolve_telegram_file_path(http, bot_token, file_id)
            content = await _download_telegram(http, bot_token, file_path)
        if content is None:
            raise AttachmentFetchError("Failed to download file from Telegram")

    mime = stored_mime or "application/octet-stream"
    filename = stored_name or f"telegram_{file_id}"
    return content, mime, filename


async def _resolve_telegram_file_path(
    http: httpx.AsyncClient, bot_token: str, file_id: str
) -> str:
    try:
        resp = await http.get(
            f"{_TELEGRAM_API_BASE}/bot{bot_token}/getFile",
            params={"file_id": file_id},
        )
        data = resp.json()
    except (httpx.RequestError, ValueError) as exc:
        raise AttachmentFetchError("Telegram getFile failed") from exc
    if resp.status_code != 200 or not data.get("ok"):
        raise AttachmentFetchError("File not found on Telegram")
    try:
        return data["result"]["file_path"]
    except (KeyError, TypeError) as exc:
        raise AttachmentFetchError("Unexpected Telegram getFile response") from exc


async def _download_telegram(
    http: httpx.AsyncClient, bot_token: str, file_path: str
) -> bytes | None:
    download_url = f"{_TELEGRAM_API_BASE}/file/bot{bot_token}/{file_path}"
    try:
        resp = await http.get(download_url)
    except httpx.RequestError:
        return None
    if resp.status_code != 200:
        return None
    return resp.content


async def fetch_email_attachment_bytes(
    db: AsyncSession, message: UcMessage, attachment_id: str
) -> tuple[bytes, str, str]:
    """Download an email attachment from wherever its transport left it.

    S3 first, provider second — the same order the ``/attachments/email`` proxy
    uses. A carrier-mailbox transport (IMAP, Gmail, Graph) uploads every
    attachment to S3 at ingest time and stores no provider handle, so the
    stored object is the only copy; AgentMail and Resend hold the binary
    themselves and are re-fetched on demand.

    Returns ``(content, mime, filename)``.
    """
    attrs = message.content_attributes or {}

    att_meta: dict = {}
    for att in attrs.get("attachments") or []:
        if att.get("attachment_id") == attachment_id:
            att_meta = att
            break

    s3_key = att_meta.get("s3_key")
    if s3_key:
        content = await get_s3_service().download_object(s3_key)
        if content is None:
            raise AttachmentFetchError("Failed to download attachment from S3")
        return (
            content,
            att_meta.get("content_type") or "application/octet-stream",
            att_meta.get("filename") or "attachment",
        )

    resend_email_id = attrs.get("resend_email_id")
    agentmail_inbox_id = attrs.get("agentmail_inbox_id")
    agentmail_message_id = attrs.get("agentmail_message_id")
    is_resend = bool(resend_email_id)
    if not is_resend and (not agentmail_inbox_id or not agentmail_message_id):
        raise AttachmentFetchError("Missing provider metadata for attachment")

    from src.services.unifiedchat_service.providers import (
        get_agentmail_email_service,
        get_resend_email_service,
    )

    provider_label = "resend" if is_resend else "agentmail"
    try:
        if is_resend:
            att_response = get_resend_email_service().get_received_attachment(
                email_id=resend_email_id,
                attachment_id=attachment_id,
            )
        else:
            att_response = get_agentmail_email_service().get_unifiedchat_attachment(
                inbox_id=agentmail_inbox_id,
                message_id=agentmail_message_id,
                attachment_id=attachment_id,
            )
        download_url = att_response.download_url
    except Exception as exc:
        raise AttachmentFetchError(
            f"Failed to retrieve attachment from {provider_label}"
        ) from exc

    async with httpx.AsyncClient(timeout=30.0) as http:
        try:
            resp = await http.get(download_url)
        except httpx.RequestError as exc:
            raise AttachmentFetchError("Failed to download attachment") from exc
    if resp.status_code != 200:
        raise AttachmentFetchError("Failed to download attachment")

    mime = att_meta.get("content_type") or resp.headers.get(
        "content-type", "application/octet-stream"
    )
    filename = att_meta.get("filename") or "attachment"
    return resp.content, mime, filename


async def attach_message_files_to_task(
    db: AsyncSession,
    *,
    task: Task,
    carrier_id: int,
    message: UcMessage,
    attachment_ref: str,
) -> TaskAttachment | None:
    """Download one file referenced by ``message`` and attach it to ``task``.

    Returns the created ``TaskAttachment`` or ``None`` if the download/upload
    failed (logged, never raised — a bad file must not abort task creation).
    """
    try:
        channel = message.channel_type
        if channel == "telegram":
            content, mime, filename = await fetch_telegram_file_bytes(
                db, message, attachment_ref
            )
        elif channel == "email":
            content, mime, filename = await fetch_email_attachment_bytes(
                db, message, attachment_ref
            )
        else:
            logger.info(
                "conversation_task_attachment_unsupported_channel",
                channel=channel,
                message_id=message.id,
            )
            return None

        if len(content) > _MAX_ATTACHMENT_BYTES:
            logger.warning(
                "conversation_task_attachment_too_large",
                message_id=message.id,
                size_bytes=len(content),
            )
            return None

        safe_name = sanitize_filename(filename)
        uid = uuid.uuid4().hex[:12]
        s3_key = f"clients/{carrier_id}/tasks/{task.id}/attachments/{uid}/{safe_name}"

        storage_type, storage_disposition = storage_headers(mime)
        if not get_s3_service().upload_file(
            content, s3_key, storage_type, content_disposition=storage_disposition
        ):
            logger.error(
                "conversation_task_attachment_upload_failed",
                task_id=task.id,
                s3_key=s3_key,
            )
            return None

        attachment = TaskAttachment(
            task_id=task.id,
            client_id=carrier_id,
            s3_key=s3_key,
            filename=safe_name,
            mime_type=mime,
            size_bytes=len(content),
            uploaded_by_id=None,  # AI-uploaded
        )
        await attachment.save(db)
        return attachment
    except Exception:
        logger.warning(
            "conversation_task_attachment_ingest_failed",
            task_id=task.id,
            message_id=message.id,
            attachment_ref=attachment_ref,
            exc_info=True,
        )
        return None
