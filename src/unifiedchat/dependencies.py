from __future__ import annotations

from typing import Any, Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession


async def get_uc_db(request: Request) -> AsyncSession:
    """Yield a DB session from the host's session factory stored on app state."""
    session_factory = request.app.state.unifiedchat_db_session
    async with session_factory() as session:
        yield session


async def get_uc_redis(request: Request) -> Redis:
    return request.app.state.unifiedchat_redis


async def get_uc_dispatcher(request: Request):
    return request.app.state.unifiedchat_dispatcher


async def get_uc_celery(request: Request):
    return request.app.state.unifiedchat_celery


async def get_uc_current_user(request: Request) -> Any:
    """
    Resolve the current active user for unifiedchat endpoints.

    Delegates to the host app's auth dependency but imports lazily
    to avoid a circular import (src.api.deps -> src.db.models ->
    src.unifiedchat -> src.unifiedchat.dependencies -> src.api.deps).
    """
    from src.api.deps import get_current_active_user, get_current_user
    from src.db.session import get_db
    from src.settings import get_settings

    settings = get_settings()
    # Extract bearer token from Authorization header
    auth_header = request.headers.get("Authorization", "")
    token = auth_header.removeprefix("Bearer ").strip() or None

    # Extract optional bot headers
    x_telegram_user_id = request.headers.get("X-Telegram-User-Id")
    x_bot_api_key = request.headers.get("X-Bot-Api-Key")

    # Get a DB session
    db_gen = get_db()
    db = await db_gen.__anext__()
    try:
        user = await get_current_user(
            db=db,
            token=token,
            settings=settings,
            x_telegram_user_id=x_telegram_user_id,
            x_bot_api_key=x_bot_api_key,
        )
        return await get_current_active_user(current_user=user)
    finally:
        try:
            await db_gen.__anext__()
        except StopAsyncIteration:
            pass


UcCurrentUser = Annotated[Any, Depends(get_uc_current_user)]


async def get_account_ids(
    current_user: UcCurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> list[int] | None:
    """
    Resolve which account_ids (client_ids) the current user can access.

    Returns None for admins (meaning "all accounts, no filter").
    Returns a list of client_ids for non-admin users.
    """
    from src.db.models.client import UserClientMembership

    if current_user.is_admin:
        return None  # No filter — admin sees everything

    result = await db.exec(
        select(UserClientMembership.client_id).where(
            UserClientMembership.user_id == current_user.id
        )
    )
    return list(result.all())


AccountScope = Annotated[list[int] | None, Depends(get_account_ids)]
