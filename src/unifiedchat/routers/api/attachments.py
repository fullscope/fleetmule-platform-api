import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.config import settings
from src.unifiedchat.dependencies import get_uc_db
from src.unifiedchat.models.message import UcMessage

logger = structlog.get_logger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"

router = APIRouter()


async def _require_auth(request: Request, token: str | None):
    """Authenticate via Authorization header or ``token`` query param.

    The query-param path is required because ``<img src>`` cannot send
    custom headers.
    """
    from src.api.deps import get_current_active_user, get_current_user
    from src.db.session import get_db
    from src.settings import get_settings

    app_settings = get_settings()
    auth_header = request.headers.get("Authorization", "")
    resolved_token = auth_header.removeprefix("Bearer ").strip() or token or None
    if not resolved_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)

    db_gen = get_db()
    db = await db_gen.__anext__()
    try:
        user = await get_current_user(
            db=db,
            token=resolved_token,
            settings=app_settings,
            x_telegram_user_id=None,
            x_bot_api_key=None,
        )
        return await get_current_active_user(current_user=user)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED) from None
    finally:
        try:
            await db_gen.__anext__()
        except StopAsyncIteration:
            pass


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
    resp = await http.get(get_file_url, params={"file_id": file_id})
    if resp.status_code != 200 or not resp.json().get("ok"):
        logger.warning(
            "telegram_get_file_failed",
            file_id=file_id,
            status_code=resp.status_code,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found on Telegram",
        )
    return resp.json()["result"]["file_path"]


@router.get("/telegram/{file_id:path}")
async def proxy_telegram_file(
    file_id: str,
    request: Request,
    token: str | None = Query(default=None),
    db: AsyncSession = Depends(get_uc_db),
):
    """Proxy a Telegram file by its file_id.

    Uses the cached ``telegram_file_path`` stored in the message
    content_attributes when available, otherwise calls ``getFile``
    to resolve it and persists the result for future requests.
    """
    await _require_auth(request, token)

    bot_token = settings.telegram_bot_token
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
        file_resp = await http.get(download_url)

        # If the cached file_path is stale, re-resolve and retry once
        if file_resp.status_code != 200:
            file_path = await _resolve_file_path(http, bot_token, file_id)
            await _persist_file_path(db, file_id, file_path)
            download_url = f"{_TELEGRAM_API_BASE}/file/bot{bot_token}/{file_path}"
            file_resp = await http.get(download_url)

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
        # triggering a download.
        disposition = "inline"
        if stored_name:
            disposition = f'inline; filename="{stored_name}"'

        return Response(
            content=file_resp.content,
            media_type=content_type,
            headers={
                "Cache-Control": "public, max-age=86400",
                "Content-Disposition": disposition,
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
