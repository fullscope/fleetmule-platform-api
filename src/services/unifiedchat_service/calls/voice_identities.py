"""Which operator identities a user actually holds.

An identity names an inbox (``operator-{user}-{inbox}-{hex}``), and the
inbound fan-out rings whatever inbox the presence set says an identity is
on. Matching only the ``operator-{user}-`` prefix let a user heartbeat an
identity naming any inbox — another carrier's — and ring there, or show as
online and busy in it. So every identity a mint issues is recorded in a
per-user Redis set, and the heartbeat accepts only recorded identities.

Tabs that minted before the set existed hold identities it never saw. Those
get one database check — is the named inbox one the user may take calls on
— and are recorded when it passes, so the hot path stays Redis-only.
"""

from __future__ import annotations

from typing import Any

import structlog
from fleetmule_core.models.user import User
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.calls.operator_identity import (
    inbox_id_from_identity,
)
from src.services.unifiedchat_service.inbox_resolver import (
    list_voice_inboxes_for_user,
)

logger = structlog.get_logger(__name__)

VOICE_IDENTITIES_KEY = "uc:voice:identities:{user_id}"
# A little over the voice token's one-hour TTL: every mint refreshes it, so
# the set outlives the newest token the user holds.
VOICE_IDENTITIES_TTL_SECONDS = 3600 + 600


def _key(user_id: int) -> str:
    return VOICE_IDENTITIES_KEY.format(user_id=user_id)


async def remember_identities(redis: Any, user_id: int, *identities: str) -> None:
    """Record identities issued to ``user_id``."""
    if redis is None or not identities:
        return
    key = _key(user_id)
    await redis.sadd(key, *identities)
    await redis.expire(key, VOICE_IDENTITIES_TTL_SECONDS)


async def unrecorded_identities(
    redis: Any, user_id: int, identities: list[str]
) -> list[str]:
    """The identities naming an inbox that were never recorded for the user.

    Identities with no inbox segment (the legacy ``operator-{user}-{hex}``
    form) name nothing to ring, so the prefix check the caller already made
    is enough for them.
    """
    scoped = [i for i in identities if inbox_id_from_identity(i) is not None]
    if not scoped:
        return []
    members = await redis.smembers(_key(user_id))
    known = {m.decode() if isinstance(m, bytes) else m for m in members}
    return [ident for ident in scoped if ident not in known]


async def identities_allowed_by_db(
    db: AsyncSession, user_id: int, identities: list[str]
) -> bool:
    """Whether every identity names an inbox the user may take calls on."""
    user = await User.find(db, user_id)
    if user is None or not user.is_active:
        return False
    allowed = {inbox.id for inbox in await list_voice_inboxes_for_user(db, user)}
    return all(inbox_id_from_identity(i) in allowed for i in identities)
