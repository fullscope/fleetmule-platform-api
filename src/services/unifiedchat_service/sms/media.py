"""S3-backed media handling for inbound and outbound Twilio SMS/MMS.

Twilio-hosted media URLs (``api.twilio.com/.../Media/...``) require HTTP Basic
auth and are eventually purged, so inbound MMS media is copied to S3 at ingest.
Outbound MMS files are uploaded to S3 and handed to Twilio as a short-lived
presigned URL (Twilio fetches the media server-side).

Only the Twilio-specific download/auth lives here; the S3 storage half is shared
with the RingCentral path via :mod:`..mms_media`.
"""

from __future__ import annotations

import httpx
import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.mms_media import (
    presign_mms_download,
    store_mms_bytes,
)
from src.services.unifiedchat_service.providers.twilio_provider import (
    get_twilio_basic_auth_for_inbox,
)

logger = structlog.get_logger(__name__)

# Twilio caps MMS media at 5 MB; skip anything larger than the download itself.
MAX_MMS_BYTES = 5 * 1024 * 1024


async def persist_inbound_mms_media(
    *,
    transport_inbox: UcInbox,
    carrier_id: int | None,
    inbox_id: int,
    media: list[dict],
) -> list[dict]:
    """Download each Twilio media item and copy it to S3.

    ``media`` items are ``{"url": <twilio_media_url>, "mime_type": <mime>}``.
    Returns attachment metadata dicts (``attachment_id`` + ``s3_key`` + …).
    Items that fail to download/upload are skipped (logged, never raised) so a
    single bad file never aborts message ingest.
    """
    auth = get_twilio_basic_auth_for_inbox(transport_inbox)
    if auth is None:
        logger.warning(
            "sms_mms_ingest_no_twilio_auth",
            inbox_id=inbox_id,
            transport_inbox_id=transport_inbox.id,
        )
        return []

    attachments: list[dict] = []
    # follow_redirects: Twilio 307s to a temporary media host; httpx strips the
    # Authorization header on the cross-origin hop, so creds never leak onward.
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as http:
        for idx, item in enumerate(media):
            url = item.get("url")
            mime = item.get("mime_type") or "application/octet-stream"
            if not url:
                continue
            try:
                resp = await http.get(url, auth=auth)
            except httpx.RequestError:
                logger.warning("sms_mms_download_failed", url=url, exc_info=True)
                continue
            if resp.status_code != 200:
                logger.warning(
                    "sms_mms_download_bad_status",
                    url=url,
                    status_code=resp.status_code,
                )
                continue
            content = resp.content
            if len(content) > MAX_MMS_BYTES:
                logger.warning(
                    "sms_mms_media_too_large", url=url, size_bytes=len(content)
                )
                continue

            mime = mime or resp.headers.get("content-type", "application/octet-stream")
            meta = store_mms_bytes(
                carrier_id=carrier_id,
                inbox_id=inbox_id,
                direction="received",
                content=content,
                mime=mime,
                idx=idx,
            )
            if meta is not None:
                attachments.append(meta)

    return attachments


def upload_outbound_mms_file(
    *,
    carrier_id: int | None,
    inbox_id: int,
    filename: str,
    content: bytes,
    content_type: str,
) -> tuple[dict, str] | None:
    """Upload an outbound file to S3.

    Returns ``(attachment_meta, presigned_url)`` where ``presigned_url`` is a
    short-lived public GET URL for Twilio to fetch the media, or ``None`` if the
    upload or presign failed.
    """
    meta = store_mms_bytes(
        carrier_id=carrier_id,
        inbox_id=inbox_id,
        direction="sent",
        content=content,
        mime=content_type or "application/octet-stream",
        filename=filename,
    )
    if meta is None:
        return None

    presigned = presign_mms_download(
        meta["s3_key"], meta["filename"], meta["mime_type"]
    )
    if not presigned:
        logger.error("sms_mms_outbound_presign_failed", s3_key=meta["s3_key"])
        return None

    return meta, presigned
