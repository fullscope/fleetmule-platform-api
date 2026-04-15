"""Admin bot allowlist check endpoints.

Provides the two allowlist endpoints used by the Telegram agent-tgbot to
verify whether a DM sender or a group is authorised to interact with the bot.

Both endpoints are protected by a signed MCP JWT (surface="tgbot").

Mounted at /api/v1/admin/bot — tagged mcp_exclude so FastMCP does not expose
them as agent tools.
"""

import structlog
from fastapi import APIRouter, Depends
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from sqlmodel import select

from src.api.deps import AsyncSessionDep, require_signed_bot_token

logger = structlog.get_logger(__name__)

router = APIRouter(dependencies=[Depends(require_signed_bot_token(surface="tgbot"))])


@router.get("/dm/check")
async def check_dm_allowed(
    db: AsyncSessionDep,
    telegram_user_id: str,
) -> dict:
    """Check if a Telegram user is allowed to DM the bot.

    Passes if:
    1. The telegram_user_id matches an active admin/super_admin user (bypass), or
    2. The telegram_user_id is explicitly whitelisted in bot_allowed_dms for any client.
    """
    from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
    from fleetmule_core.models.rbac import Role, UserRoleAssignment
    from fleetmule_core.models.user import User

    # 1. Admin / super_admin bypass — DP.7b: read from junction table.
    admin_result = await db.execute(
        select(User)
        .join(UserRoleAssignment, UserRoleAssignment.user_id == User.id)
        .join(Role, Role.id == UserRoleAssignment.role_id)
        .where(
            User.telegram_chat_id == telegram_user_id,
            Role.key.in_(["admin", "super_admin"]),
            User.is_active == True,  # noqa: E712
        )
    )
    if admin_result.scalars().first():
        return {"allowed": True, "client_id": None}

    # 2. Explicit whitelist
    dm_result = await db.execute(
        select(BotAllowedDM).where(
            BotAllowedDM.telegram_user_id == telegram_user_id,
            BotAllowedDM.is_active == True,  # noqa: E712
        )
    )
    dm = dm_result.scalars().first()
    if dm:
        return {"allowed": True, "client_id": dm.client_id}

    return {"allowed": False, "client_id": None}


@router.get("/groups/check")
async def check_group_allowed(
    db: AsyncSessionDep,
    telegram_group_id: str,
) -> dict:
    """Check if a Telegram group is whitelisted for any client.

    Used by the bot to verify group authorization on join.
    """
    stmt = select(BotAllowedGroup).where(
        BotAllowedGroup.telegram_group_id == telegram_group_id,
        BotAllowedGroup.is_active == True,  # noqa: E712
    )
    result = await db.execute(stmt)
    group = result.scalars().first()

    if group:
        from fleetmule_core.models.carrier import Carrier as Client

        client_obj = await Client.find(db, group.client_id)
        read_all = False
        if client_obj and client_obj.settings:
            tb = client_obj.settings.get("telegram_bot") or {}
            read_all = bool(tb.get("read_all_messages", False))
        return {
            "allowed": True,
            "client_id": group.client_id,
            "read_all_messages": read_all,
        }
    return {"allowed": False, "client_id": None, "read_all_messages": False}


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
    from fleetmule_core.models.user import User

    result = await db.execute(
        select(User).where(User.telegram_chat_id == telegram_user_id)
    )
    user = result.scalars().first()
    if user is None:
        return {"linked": False, "is_active": False, "user_id": None}
    return {
        "linked": True,
        "is_active": bool(user.is_active),
        "user_id": user.id,
    }
