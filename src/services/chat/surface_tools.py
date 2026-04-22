"""Web-surface tools for the fleetmule-web AI assistant.

These are pydantic-ai tool callables passed as ``surface_tools`` to
``UserAgentBundle`` / ``build_orchestrator``.  They are registered directly
on the orchestrator (not via MCP) so they have access to ``RunContext``
and thus ``PlatformDeps``.

Because surface tools are NOT called through FastAPI's dependency injection
layer, they must open their own DB session via ``AsyncSessionPool``.

Current tools
-------------
* ``select_conversation_client`` — persist a tenant selection on the
  current global conversation so that subsequent turns carry
  ``PlatformDeps.client_id`` automatically.
"""

from __future__ import annotations

import structlog
from fleetmule_agents.core.deps import PlatformDeps
from fleetmule_core.db.session import AsyncSessionPool
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation
from fleetmule_core.models.user import User
from pydantic_ai import RunContext
from sqlmodel import select

from src.core.security import ADMIN_ROLES

logger = structlog.get_logger(__name__)


async def select_conversation_client(
    ctx: RunContext[PlatformDeps],
    client_id: int,
) -> dict:
    """Persist the user's chosen tenant on this conversation.

    Call this as soon as the user indicates which company/carrier they want
    to work with.  After a successful call the conversation is permanently
    bound to that client and all subsequent turns will use that ``client_id``
    automatically — you do NOT need to ask the user again.

    Args:
        client_id: The numeric id of the client/carrier to bind.

    Returns:
        A dict with ``status`` = ``"ok"``, ``"forbidden"``, or
        ``"not_found"``.  Always returns a dict — never raises.
    """
    deps = ctx.deps
    conversation_id_str: str | None = (deps.metadata or {}).get("conversation_id")
    external_user_id: str = deps.external_user_id

    log = logger.bind(
        conversation_id=conversation_id_str,
        user_id=external_user_id,
        requested_client_id=client_id,
    )

    async with AsyncSessionPool() as db:
        # ── 1. Resolve the requesting user ────────────────────────────────
        try:
            user_id_int = int(external_user_id)
        except (ValueError, TypeError):
            log.warning("select_conversation_client_invalid_user_id")
            return {
                "status": "not_found",
                "client_id": client_id,
                "message": "Could not resolve user.",
            }

        user = await User.find(db, id=user_id_int)
        if user is None:
            log.warning("select_conversation_client_user_not_found")
            return {
                "status": "not_found",
                "client_id": client_id,
                "message": "User not found.",
            }

        # ── 2. Resolve the target client ───────────────────────────────────
        target_client = await Client.find(db, client_id)
        if target_client is None:
            log.info("select_conversation_client_client_not_found")
            return {"status": "not_found", "client_id": client_id}

        # ── 3. Access-control check ────────────────────────────────────────
        is_admin = user.role is not None and user.role.value in ADMIN_ROLES
        if not is_admin:
            result = await db.execute(  # type: ignore[deprecated]
                select(UserClientMembership).where(
                    UserClientMembership.user_id == user_id_int,
                    UserClientMembership.client_id == client_id,
                )
            )
            if result.scalars().one_or_none() is None:
                log.info("select_conversation_client_access_denied")
                return {
                    "status": "forbidden",
                    "client_id": client_id,
                    "message": "You do not have access to this client.",
                }

        # ── 4. Persist the binding ─────────────────────────────────────────
        if conversation_id_str:
            from uuid import UUID  # noqa: PLC0415

            try:
                conv_uuid = UUID(conversation_id_str)
                conv = await ChatConversation.find(db, conv_uuid)
                if conv is not None:
                    conv.client_id = client_id
                    await conv.save(db)
                    log.info(
                        "select_conversation_client_bound",
                        client_name=target_client.name,
                    )
                else:
                    log.warning("select_conversation_client_conv_not_found")
            except (ValueError, Exception):
                log.warning(
                    "select_conversation_client_conv_lookup_failed", exc_info=True
                )

        return {
            "status": "ok",
            "client_id": client_id,
            "client_name": target_client.name,
        }
