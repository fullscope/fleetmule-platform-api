"""Which access tokens still sign their user in (ENG-1020).

A token used to carry only ``sub``, ``exp`` and ``type``, so nothing could end
one before it expired: logout cleared only the browser's copy, and a password
change or reset left every other device signed in. fleetmule-core keeps a
``users.token_version``; every token carries the value it was minted at
(``ver``), and :func:`token_is_current` refuses one minted at an older value.
:func:`revoke_sessions` raises the version, which ends every session the
account has, on every device.

The version is read off the user rather than imported, because the pinned
fleetmule-core may predate it: there every account reads as version 0, every
token as current, and :func:`revoke_sessions` revokes nothing — sign-in works
exactly as it did before. :data:`SESSIONS_REVOCABLE` says which. Both the
``getattr`` and the flag go with the pin bump past the release carrying
``user_service.revoke_sessions``.

A token minted before this change carries no ``ver`` and reads as 0, the
version every account starts at, so deploying it signs nobody out.

Every token also carries ``iat``, and :func:`lifetime_ok` refuses one minted
to live longer than ``ACCESS_TOKEN_EXPIRE_MINUTES`` — at most a day in prod
and staging (CASA 2.2.3) — whichever path minted it. A token minted before
``iat`` returned has none and is judged on its version alone; none was
minted to live longer than seven days.
"""

from __future__ import annotations

from typing import Any

from fleetmule_core.services import user_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token
from src.settings import get_settings

_REVOKE = getattr(user_service, "revoke_sessions", None)

#: Whether the installed fleetmule-core can end sessions at all.
SESSIONS_REVOCABLE = _REVOKE is not None


def token_version(user: Any) -> int:
    """The version a token minted for *user* now must carry."""
    return getattr(user, "token_version", 0)


def token_is_current(payload: dict, user: Any) -> bool:
    """Whether a decoded access token was minted at *user*'s current version,
    to live no longer than a sign-in may (:func:`lifetime_ok`).

    ``ver`` absent is a token minted before versions existed, read as 0. A
    value that is not a plain integer is refused rather than coerced: ``True``
    is an ``int`` in Python and would equal version 1.
    """
    claimed = payload.get("ver", 0)
    if not isinstance(claimed, int) or isinstance(claimed, bool):
        return False
    return claimed == token_version(user) and lifetime_ok(payload)


def lifetime_ok(payload: dict) -> bool:
    """Whether a decoded access token was minted to live no longer than a
    sign-in may (``ACCESS_TOKEN_EXPIRE_MINUTES``).

    No ``iat`` is a token minted before tokens carried one; an ``iat`` or
    ``exp`` that is not a plain integer is refused, as :func:`token_is_current`
    refuses such a ``ver``.
    """
    issued, expires = payload.get("iat"), payload.get("exp")
    if issued is None:
        return True
    if not all(
        isinstance(v, int) and not isinstance(v, bool) for v in (issued, expires)
    ):
        return False
    return expires - issued <= get_settings().ACCESS_TOKEN_EXPIRE_MINUTES * 60


async def revoke_sessions(db: AsyncSession, user: Any) -> int:
    """End every session *user* has; return the version new tokens carry.

    Flushes and does not commit: the caller's commit ends the sessions, so a
    request that fails after this signs nobody out. A no-op at a
    fleetmule-core pin without versions.
    """
    if _REVOKE is None:
        return token_version(user)
    return await _REVOKE(db, user.id)


async def end_sessions_keeping_this_one(db: AsyncSession, user: Any) -> str:
    """End every session *user* has and return a token for the device asking.

    For a change the user makes while signed in (password, email, 2FA): every
    other device must sign in again, and the one that made the change carries
    on with the returned token. Flushes and does not commit, like
    :func:`revoke_sessions`.
    """
    version = await revoke_sessions(db, user)
    return create_access_token(user.id, token_version=version)
