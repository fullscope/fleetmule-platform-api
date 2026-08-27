"""Admin bot allowlist check endpoints.

Verify whether a DM sender or a group is authorised to interact with the bot,
and whether a Telegram account is linked to a live Fleetmule user.  Each
endpoint answers by asking the same ``fleetmule_core`` service the bot itself
uses, so the two surfaces cannot disagree about which carrier a chat is.

Every endpoint is protected by a signed MCP JWT (surface="tgbot").

Mounted at /api/v1/admin/bot — no ``agent:*`` tag, so FastMCP does not expose
them as agent tools.
"""

import structlog
from fastapi import APIRouter, Depends
from fleetmule_core.services import admin_service, user_service

from src.api.deps import AsyncSessionDep, require_signed_bot_token

logger = structlog.get_logger(__name__)

router = APIRouter(dependencies=[Depends(require_signed_bot_token(surface="tgbot"))])


@router.get("/dm/check")
async def check_dm_allowed(
    db: AsyncSessionDep,
    telegram_user_id: str,
) -> dict:
    """Check if a Telegram user is allowed to DM the bot.

    Delegates to ``admin_service.is_dm_allowed`` rather than restating the
    rule: which carrier a DM belongs to decides which tenant the bot writes
    into, and a second copy of that decision here is one that drifts from the
    one the bot itself applies.

    ``client_id`` is null for an admin and for a DM allow-listed for more than
    one carrier — in both cases the allowlist does not name a single carrier
    and the surface asks.
    """
    allowed, client_id = await admin_service.is_dm_allowed(db, telegram_user_id)
    return {"allowed": allowed, "client_id": client_id}


@router.get("/groups/check")
async def check_group_allowed(
    db: AsyncSessionDep,
    telegram_group_id: str,
) -> dict:
    """Check if a Telegram group is whitelisted for any client.

    Used by the bot to verify group authorization on join.  Delegates to
    ``admin_service.resolve_group`` so a group registered to several carriers
    resolves the same way here as it does on every turn.
    """
    allowed, client_id, read_all = await admin_service.resolve_group(
        db, telegram_group_id
    )
    return {
        "allowed": allowed,
        "client_id": client_id,
        "read_all_messages": read_all,
    }


@router.get("/user/check")
async def check_user_linked(
    db: AsyncSessionDep,
    telegram_user_id: str,
) -> dict:
    """Check if a Telegram user has a linked, active Fleetmule account.

    Used by the bot in place of ``GET /api/v1/users/me`` — that endpoint runs
    the full ``get_current_user`` dependency which decodes the bearer token
    with ``SECRET_KEY``, but the bot signs its JWT with ``BOT_API_KEY``. This
    endpoint lives under ``admin_bot`` which uses ``require_signed_bot_token``
    (the HS256/BOT_API_KEY path) so the bot's JWT is accepted.

    Returns:
        ``{"linked": bool, "is_active": bool, "user_id": int | None}``
    """
    user = await user_service.find_by_telegram_id(db, telegram_user_id)
    if user is None:
        return {"linked": False, "is_active": False, "user_id": None}
    return {
        "linked": True,
        "is_active": bool(user.is_active),
        "user_id": user.id,
    }
