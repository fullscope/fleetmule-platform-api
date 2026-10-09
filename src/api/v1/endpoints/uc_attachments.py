import httpx
import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response
from fleetmule_core.db.session import get_db
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.utils.html_documents import safe_browser_response_headers
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import authenticate_request, get_uc_db
from src.services.unifiedchat_service.channel_permissions import message_viewable_by
from src.settings import get_settings

logger = structlog.get_logger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"

# Every response here is authorised for the caller (carrier and channel), so
# only the caller's browser may keep it — never a shared cache.
_CACHE_CONTROL = "private, max-age=86400"

router = APIRouter()


async def _lookup_cached_file_info(
    db: AsyncSession, file_id: str
) -> tuple[str | None, str | None, str | None]:
    """Look up cached file info from the message content_attributes.

    Returns ``(telegram_file_path, mime_type, file_name)``.
    """
    result = await db.exec(
        select(UcMessage).where(
            UcMessage.content_attributes["telegram_file_id"].as_string() == file_id
        )
    )
    msg = result.first()
    if msg:
        attrs = msg.content_attributes or {}
        return (
            attrs.get("telegram_file_path"),
            attrs.get("mime_type"),
            attrs.get("file_name"),
        )
    return None, None, None


async def _resolve_file_path(
    http: httpx.AsyncClient, bot_token: str, file_id: str
) -> str:
    """Call Telegram getFile API to resolve file_id → file_path."""
    get_file_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/getFile"
    try:
        resp = await http.get(get_file_url, params={"file_id": file_id})
    except httpx.RequestError as exc:
        logger.warning(
            "telegram_get_file_request_failed", file_id=file_id, error=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Telegram API is unavailable",
        ) from None

    try:
        data = resp.json()
    except ValueError:
        logger.warning("telegram_get_file_invalid_json", file_id=file_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid response from Telegram API",
        ) from None

    if resp.status_code != 200 or not data.get("ok"):
        logger.warning(
            "telegram_get_file_failed",
            file_id=file_id,
            status_code=resp.status_code,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found on Telegram",
        )

    try:
        return data["result"]["file_path"]
    except (KeyError, TypeError):
        logger.warning("telegram_get_file_missing_path", file_id=file_id, data=data)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unexpected response format from Telegram API",
        ) from None


#: Messages sharing one Telegram file id that are checked for one the caller
#: may open — the same file forwarded into several chats.
_FILE_HOLDERS_CHECKED = 50


def _holds_telegram_file(msg: UcMessage, file_id: str) -> bool:
    """A single file keeps its id at the top level; an album or a multi-file
    send keeps one per ``attachments`` item."""
    attrs = msg.content_attributes or {}
    if attrs.get("telegram_file_id") == file_id:
        return True
    items = attrs.get("attachments")
    return isinstance(items, list) and any(
        isinstance(item, dict) and item.get("telegram_file_id") == file_id
        for item in items
    )


@router.get("/telegram/{file_id:path}")
async def proxy_telegram_file(
    file_id: str,
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Proxy a Telegram file by its file_id.

    Served only for a file carried by a message the caller may open (see
    ``message_viewable_by``). Uses the cached ``telegram_file_path`` stored in
    the message content_attributes when available, otherwise calls ``getFile``
    to resolve it and persists the result for future requests.
    """
    current_user = await authenticate_request(request)
    # The text match on ``attachments`` only narrows the candidates;
    # ``_holds_telegram_file`` decides.
    holders = await db.exec(
        select(UcMessage)
        .where(
            sa.or_(
                UcMessage.content_attributes["telegram_file_id"].as_string() == file_id,
                sa.cast(UcMessage.content_attributes["attachments"], sa.Text).contains(
                    file_id, autoescape=True
                ),
            )
        )
        .order_by(UcMessage.id.desc())
        .limit(_FILE_HOLDERS_CHECKED)
    )
    for holder in holders.all():
        if _holds_telegram_file(holder, file_id) and await message_viewable_by(
            main_db, current_user, holder
        ):
            break
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )

    bot_token = get_settings().unifiedchat.telegram.bot_token.get_secret_value()
    if not bot_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Telegram bot not configured",
        )

    # Try the DB cache first
    file_path, stored_mime, stored_name = await _lookup_cached_file_info(db, file_id)

    async with httpx.AsyncClient(timeout=30.0) as http:
        if not file_path:
            # Cache miss — call getFile and persist the result
            file_path = await _resolve_file_path(http, bot_token, file_id)
            await _persist_file_path(db, file_id, file_path)

        # Download the file from Telegram using the cached file_path
        download_url = f"{_TELEGRAM_API_BASE}/file/bot{bot_token}/{file_path}"
        try:
            file_resp = await http.get(download_url)
        except httpx.RequestError as exc:
            logger.warning(
                "telegram_file_download_failed",
                file_id=file_id,
                download_url=download_url,
                error=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Telegram file server is unavailable",
            ) from None

        # If the cached file_path is stale, re-resolve and retry once
        if file_resp.status_code != 200:
            file_path = await _resolve_file_path(http, bot_token, file_id)
            await _persist_file_path(db, file_id, file_path)
            download_url = f"{_TELEGRAM_API_BASE}/file/bot{bot_token}/{file_path}"
            try:
                file_resp = await http.get(download_url)
            except httpx.RequestError as exc:
                logger.warning(
                    "telegram_file_download_retry_failed",
                    file_id=file_id,
                    download_url=download_url,
                    error=str(exc),
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Telegram file server is unavailable",
                ) from None

        if file_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to download file from Telegram",
            )

        # Prefer the stored mime_type from the Telegram webhook payload;
        # Telegram's file-download API often returns application/octet-stream.
        tg_content_type = file_resp.headers.get(
            "content-type", "application/octet-stream"
        )
        content_type = stored_mime or tg_content_type

        # Serve inline so PDFs / images render in the browser instead of
        # triggering a download — except markup, which is forced to an
        # attachment download (rendering a sender-supplied .html here would be
        # stored XSS against this API origin).
        from src.utils.filename import sanitize_filename

        safe_name = sanitize_filename(stored_name) if stored_name else None
        media_type, disposition = safe_browser_response_headers(content_type, safe_name)

        return Response(
            content=file_resp.content,
            media_type=media_type,
            headers={
                "Cache-Control": _CACHE_CONTROL,
                "Content-Disposition": disposition,
                # Never let the browser second-guess the declared type — that
                # is how a "harmless" attachment becomes an HTML page.
                "X-Content-Type-Options": "nosniff",
            },
        )


@router.get("/email/{attachment_id}")
async def proxy_email_attachment(
    attachment_id: str,
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Proxy an email attachment by its attachment_id.

    Looks up the message that contains the attachment, then calls the owning
    provider (AgentMail or Resend) to obtain a temporary presigned download
    URL and streams the file content back to the client. The resolved URL is
    cached on the message until shortly before it expires.
    """
    current_user = await authenticate_request(request)

    # Find the message containing this attachment via JSONB text search
    import sqlalchemy as sa

    result = await db.exec(
        select(UcMessage).where(
            sa.cast(UcMessage.content_attributes["attachments"], sa.Text).contains(
                attachment_id
            )
        )
    )
    msg = result.first()

    if not msg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attachment not found",
        )

    # Tenant isolation: verify the requesting user has access to the
    # message's carrier.  Carrier-scoped messages require explicit
    # ``user_carrier_roles`` membership.  ``carrier_id IS NULL`` messages
    # (platform primary inbox) are additionally accessible to
    # ``super_admin``/``admin``, mirroring ``get_uc_carrier_scope``.
    from fleetmule_core.models.user import SystemRoleEnum

    if msg.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Attachment not found",
            )
    else:
        membership_result = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == msg.carrier_id,
            )
        )
        if membership_result.first() is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Attachment not found",
            )
    # Per-role channel access, as the message list applies it.
    if not await message_viewable_by(main_db, current_user, msg):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )

    attrs = msg.content_attributes or {}

    # Find attachment metadata for content-type / filename
    att_meta = {}
    att_index = -1
    for idx, att in enumerate(attrs.get("attachments") or []):
        if att.get("attachment_id") == attachment_id:
            att_meta = att
            att_index = idx
            break

    # IMAP attachments are persisted to S3 at ingest time — there is no
    # provider to re-fetch from, so serve the stored object directly.
    s3_key = att_meta.get("s3_key")
    if s3_key:
        from fleetmule_core.integrations.s3.s3_service import get_s3_service

        from src.utils.filename import sanitize_filename

        content = await get_s3_service().download_object(s3_key)
        if content is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to download attachment",
            )
        content_type = att_meta.get("content_type") or "application/octet-stream"
        filename = sanitize_filename(att_meta.get("filename", "attachment"))
        media_type, disposition = safe_browser_response_headers(content_type, filename)
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Cache-Control": _CACHE_CONTROL,
                "Content-Disposition": disposition,
                # Never let the browser second-guess the declared type — that
                # is how a "harmless" attachment becomes an HTML page.
                "X-Content-Type-Options": "nosniff",
            },
        )

    resend_email_id = attrs.get("resend_email_id")
    agentmail_inbox_id = attrs.get("agentmail_inbox_id")
    agentmail_message_id = attrs.get("agentmail_message_id")
    is_resend = bool(resend_email_id)

    if not is_resend and (not agentmail_inbox_id or not agentmail_message_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Missing provider metadata for attachment",
        )

    # Check for a cached download_url that hasn't expired yet
    from datetime import UTC, datetime, timedelta

    cached_url = att_meta.get("cached_download_url")
    cached_expires = att_meta.get("cached_expires_at")
    download_url = None

    if cached_url and cached_expires:
        try:
            expires_at = datetime.fromisoformat(cached_expires)
            # Use the cached URL if it expires more than 5 minutes from now
            now = datetime.now(UTC)
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at > now + timedelta(minutes=5):
                download_url = cached_url
        except (ValueError, TypeError) as exc:
            logger.debug(
                "cached_attachment_expiry_parse_failed",
                cached_expires=cached_expires,
                error=str(exc),
            )

    provider_label = "resend" if is_resend else "agentmail"

    def _resolve_fresh_download():
        """Resolve a fresh presigned URL from whichever provider owns this message."""
        from src.services.unifiedchat_service.providers import (
            get_agentmail_email_service,
            get_resend_email_service,
        )

        if is_resend:
            return get_resend_email_service().get_received_attachment(
                email_id=resend_email_id,
                attachment_id=attachment_id,
            )
        return get_agentmail_email_service().get_unifiedchat_attachment(
            inbox_id=agentmail_inbox_id,
            message_id=agentmail_message_id,
            attachment_id=attachment_id,
        )

    async def _persist_cached_url(att_response) -> None:
        if att_index < 0:
            return
        attachments_list = list(attrs.get("attachments") or [])
        attachments_list[att_index] = {
            **attachments_list[att_index],
            "cached_download_url": att_response.download_url,
            "cached_expires_at": att_response.expires_at.isoformat(),
        }
        msg.content_attributes = {**attrs, "attachments": attachments_list}
        await msg.save(db)

    if not download_url:
        # Cache miss or expired — resolve a fresh URL from the provider.
        try:
            att_response = _resolve_fresh_download()
            download_url = att_response.download_url
            await _persist_cached_url(att_response)
        except Exception as exc:
            logger.warning(
                "attachment_url_resolve_failed",
                provider=provider_label,
                attachment_id=attachment_id,
                exc_info=True,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to retrieve attachment",
            ) from exc

    # Download the file from the (possibly cached) presigned URL
    async with httpx.AsyncClient(timeout=30.0) as http:
        try:
            file_resp = await http.get(download_url)
        except httpx.RequestError as exc:
            logger.warning(
                "attachment_download_request_failed",
                attachment_id=attachment_id,
                error=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to download attachment",
            ) from None

        # If the cached URL is stale, re-resolve and retry once
        if file_resp.status_code != 200 and cached_url:
            try:
                att_response = _resolve_fresh_download()
                download_url = att_response.download_url
                await _persist_cached_url(att_response)

                try:
                    file_resp = await http.get(download_url)
                except httpx.RequestError:
                    logger.warning("attachment_download_retry_failed", exc_info=True)
            except Exception:
                logger.warning("attachment_download_failed", exc_info=True)

        if file_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to download attachment",
            )

        content_type = att_meta.get("content_type") or file_resp.headers.get(
            "content-type", "application/octet-stream"
        )
        from src.utils.filename import sanitize_filename

        filename = sanitize_filename(att_meta.get("filename", "attachment"))
        media_type, disposition = safe_browser_response_headers(content_type, filename)

        return Response(
            content=file_resp.content,
            media_type=media_type,
            headers={
                "Cache-Control": _CACHE_CONTROL,
                "Content-Disposition": disposition,
                # Never let the browser second-guess the declared type — that
                # is how a "harmless" attachment becomes an HTML page.
                "X-Content-Type-Options": "nosniff",
            },
        )


async def _authorize_attachment_message(
    db: AsyncSession,
    main_db: AsyncSession,
    current_user,
    attachment_id: str,
) -> UcMessage:
    """Find the message owning ``attachment_id`` and enforce tenant isolation.

    Mirrors the access rules in ``proxy_email_attachment``: carrier-scoped
    messages require explicit ``user_carrier_roles`` membership; ``carrier_id
    IS NULL`` (platform primary inbox) messages are additionally visible to
    ``super_admin``/``admin``. Raises 404 on miss or denial (never leaks
    existence).
    """
    import sqlalchemy as sa
    from fleetmule_core.models.user import SystemRoleEnum

    result = await db.exec(
        select(UcMessage).where(
            sa.cast(UcMessage.content_attributes["attachments"], sa.Text).contains(
                attachment_id
            )
        )
    )
    msg = result.first()
    if not msg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )

    if msg.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
            )
    else:
        membership_result = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == msg.carrier_id,
            )
        )
        if membership_result.first() is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
            )
    # Per-role channel access, as the message list applies it.
    if not await message_viewable_by(main_db, current_user, msg):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )
    return msg


@router.get("/sms/{attachment_id}")
async def proxy_sms_attachment(
    attachment_id: str,
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Serve an SMS/MMS attachment that was copied to S3 at ingest/send time.

    Twilio media is persisted to S3 (see ``sms/media.py``), so this streams the
    stored object directly by its ``s3_key`` — there is no provider to re-fetch
    from.
    """
    current_user = await authenticate_request(request)
    msg = await _authorize_attachment_message(db, main_db, current_user, attachment_id)

    attrs = msg.content_attributes or {}
    att_meta: dict = {}
    for att in attrs.get("attachments") or []:
        if att.get("attachment_id") == attachment_id:
            att_meta = att
            break

    s3_key = att_meta.get("s3_key")
    if not s3_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found"
        )

    from fleetmule_core.integrations.s3.s3_service import get_s3_service

    from src.utils.filename import sanitize_filename

    content = await get_s3_service().download_object(s3_key)
    if content is None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to download attachment",
        )
    content_type = att_meta.get("content_type") or "application/octet-stream"
    filename = sanitize_filename(att_meta.get("filename", "attachment"))
    media_type, disposition = safe_browser_response_headers(content_type, filename)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": _CACHE_CONTROL,
            "Content-Disposition": disposition,
            "X-Content-Type-Options": "nosniff",
        },
    )


async def _persist_file_path(db: AsyncSession, file_id: str, file_path: str) -> None:
    """Update the cached telegram_file_path in the message content_attributes."""
    result = await db.exec(
        select(UcMessage).where(
            UcMessage.content_attributes["telegram_file_id"].as_string() == file_id
        )
    )
    msg = result.first()
    if msg:
        attrs = dict(msg.content_attributes or {})
        attrs["telegram_file_path"] = file_path
        msg.content_attributes = attrs
        await msg.save(db)
