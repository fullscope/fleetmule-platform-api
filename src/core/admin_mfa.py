"""Whether this request may use what the platform admin role adds (ENG-1067).

An admin's bearer token carries the ``mfa`` claim only when it was minted by a
sign-in that passed a second factor. A token without it predates 2FA being
required of admins, was issued before the account became one, or was minted
for an agent-action replay: it keeps what any account holds and loses every
admin power. Here rather than in ``src.api.deps`` so the services that decide
platform powers (the platform inbox, its channels) read the same rule.
"""

from contextvars import ContextVar

from fleetmule_core.models.user import SystemRoleEnum, User

PLATFORM_ADMIN_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)

#: Whether this request's bearer access token carries the ``mfa`` claim, for the
#: admin gates. ``None`` when the request did not authenticate with one —
#: in-process tools, the bot key, MCP OAuth — and those paths are left as they
#: were. ``get_current_user`` sets it on entry, so a value from an earlier
#: request in the same context (one test driving several) never survives.
_bearer_mfa: ContextVar[bool | None] = ContextVar("fleetmule_bearer_mfa", default=None)


def admin_mfa_missing(user: User) -> bool:
    """Is *user* an admin on a bearer token minted without a second factor?"""
    return user.role in PLATFORM_ADMIN_ROLES and _bearer_mfa.get() is False


def holds_platform_admin(user: User) -> bool:
    """Does *user* hold the platform admin role on this request?

    Use this, never ``user.role in PLATFORM_ADMIN_ROLES``, wherever the caller's
    own admin role grants something: an admin on a token without the ``mfa``
    claim is answered as the account it would be without the role. Describing
    another account's role (a listing's ``is_admin``, who a call rings) is not
    such a check.
    """
    return user.role in PLATFORM_ADMIN_ROLES and not admin_mfa_missing(user)
