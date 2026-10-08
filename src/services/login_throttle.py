"""Per-account sign-in attempt counter (ENG-1021).

The slowapi limit on the auth routes is per client IP and per process: the IP
comes from ``X-Forwarded-For``, which a client can vary when
``PROXY_TRUSTED_HOSTS`` is ``"*"``, and each ECS task keeps its own count. So
it slows a careless script and stops nothing aimed at one account. This counts
per *account* in Redis, shared by every task, whatever the IP.

- Password login is keyed on a fingerprint of the address as typed, whether
  or not it is registered — a lock that only registered addresses could hit
  would say which ones are.
- The 2FA step is keyed on the user id its MFA token names: a six-digit code
  is the smaller secret, and a fresh MFA token per attempt must not reset it.

Every attempt is counted, atomically, *before* anything is checked, and a
success clears the count — so what accumulates is attempts not followed by a
success. Counting only failures, after the password check, would let a burst
of parallel guesses all pass the "locked?" read before any of them was
recorded; one ``INCR`` per attempt serialises them in Redis. A refused attempt
is never checked, so a lock is not an oracle for the right password. It lifts
when the window that started at the first attempt ends, or when the password
is reset — which is what a locked-out person does next — and a reset lifts the
2FA lock too (``clear_account``).

The price of a lock that does not depend on the caller's IP is that anyone can
lock an address for one window by guessing at it. A window is minutes, a
reset lifts it, and every guess still costs the guesser.

Redis being absent or broken admits the attempt: sign-in must not depend on
the cache, and the per-IP limit still applies.
"""

from __future__ import annotations

import asyncio

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.core.security import email_fingerprint
from src.settings import get_settings

logger = structlog.get_logger(__name__)

_client: Redis | None = None

_REDIS_ERRORS = (RedisError, OSError, asyncio.TimeoutError)

# INCR and EXPIRE in one script: a counter left without its expiry would lock
# the account for good. The expiry is set on the first attempt only, so the
# window does not slide with every attempt — and set again on a key that has
# somehow lost it. A script rather than ``EXPIRE … NX``, which needs Redis 7:
# on an older server the NX form aborts the whole transaction, and the lock
# would silently never engage. Returns ``{count, ttl}``.
_COUNT_ATTEMPT = """
local n = redis.call('INCR', KEYS[1])
if n == 1 or redis.call('TTL', KEYS[1]) == -1 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return {n, redis.call('TTL', KEYS[1])}
"""


def _redis() -> Redis | None:
    global _client  # noqa: PLW0603
    if _client is None:
        url = get_settings().REDIS_URL
        if not url:
            return None
        # Short timeouts: this sits in front of every sign-in, and an
        # unreachable Redis must cost a moment, not the request.
        _client = Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
    return _client


def password_key(typed_email: str) -> str:
    return f"auth:login_fail:pw:{email_fingerprint(typed_email)}"


def mfa_key(user_id: int) -> str:
    return f"auth:login_fail:mfa:{user_id}"


async def admit(key: str) -> int | None:
    """Count one attempt on *key*.

    Returns ``None`` to let it through, or the seconds until *key* may try
    again when it has used up ``LOGIN_FAILURE_LIMIT`` attempts in the window.
    """
    redis = _redis()
    if redis is None:
        return None
    s = get_settings()
    try:
        count, ttl = await redis.eval(
            _COUNT_ATTEMPT, 1, key, s.LOGIN_FAILURE_WINDOW_SECONDS
        )
    except _REDIS_ERRORS:
        logger.warning("login_throttle_unavailable", op="admit")
        return None
    if int(count) <= s.LOGIN_FAILURE_LIMIT:
        return None
    return int(ttl) if int(ttl) > 0 else s.LOGIN_FAILURE_WINDOW_SECONDS


async def clear(key: str) -> None:
    """Forget *key*'s attempts — called once one succeeds."""
    redis = _redis()
    if redis is None:
        return
    try:
        await redis.delete(key)
    except _REDIS_ERRORS:
        logger.warning("login_throttle_unavailable", op="clear")


async def clear_account(user_id: int, email: str) -> None:
    """Lift both locks on one account — every password reset calls this.

    The password lock is keyed on the address and the 2FA lock on the user id,
    so a reset that cleared only one would leave a locked-out 2FA user locked
    out after setting a new password.
    """
    await clear(password_key(email))
    await clear(mfa_key(user_id))
