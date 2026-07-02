"""S3-backed media handling for inbound RingCentral MMS.

RingCentral attachment URIs are account-scoped and require a bearer token, so
inbound MMS media is copied to S3 at ingest and served through the shared
``/attachments/sms`` proxy. The S3 storage half is shared with the Twilio path
via :mod:`..mms_media`; only the RC-specific download lives here.
"""

from __future__ import annotations

import structlog

from src.services.unifiedchat_service.mms_media import store_mms_bytes
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralService,
    RingCentralServiceError,
)

logger = structlog.get_logger(__name__)

# Inbound safety cap — RC MMS from external carriers is small, but bound it.
MAX_MMS_BYTES = 25 * 1024 * 1024


async def persist_inbound_rc_mms_media(
    *,
    service: RingCentralService,
    carrier_id: int | None,
    inbox_id: int,
    media: list[dict],
) -> list[dict]:
    """Download each RC media attachment and copy it to S3.

    ``media`` items are ``{"url": <rc_attachment_uri>, "mime_type": <mime>}``.
    Returns attachment metadata dicts (``attachment_id`` + ``s3_key`` + …).
    Items that fail to download/upload are skipped (logged, never raised).
    """
    attachments: list[dict] = []
    for idx, item in enumerate(media):
        uri = item.get("url")
        mime = item.get("mime_type") or "application/octet-stream"
        if not uri:
            continue
        try:
            content = await service.fetch_attachment_media(uri)
        except RingCentralServiceError:
            logger.warning("rc_mms_download_failed", uri=uri, exc_info=True)
            continue
        if len(content) > MAX_MMS_BYTES:
            logger.warning("rc_mms_media_too_large", uri=uri, size_bytes=len(content))
            continue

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
