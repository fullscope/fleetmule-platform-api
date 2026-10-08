"""Per-account sign-in attempt counter (ENG-1021).

The slowapi limit on the auth routes is per client IP, so it stops one address
and nothing aimed at one account from many. This counts per *account* in
Redis, shared by every task, whatever the IP.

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
is reset — which is what a locked-out person does next.

The price of a lock that does not depend on the caller's IP is that anyone can
lock an address for one window by guessing at it. A window is minutes, a
reset lifts it, and every guess still costs the guesser.

Two more counters use the same script, each with its own limit and window
(ENG-1044):

- Reset emails per typed address and client address, and per typed address
  alone as a higher ceiling (``reset_key``): every request counts, real address
  or not, and past a limit the request is acknowledged like any other and sends
  nothing — so a script cannot fill somebody's inbox. The per-caller count is
  what keeps a stranger's requests from silencing the owner's reset mail; only
  requests that count there reach the ceiling.
- Wrong ``X-Bot-Api-Key`` values per client address (``bot_key_key``). Only
  failures are counted: the bot sends every user's token exchange from one
  address, so counting every attempt would lock the bot out. A wrong key is
  counted with ``admit`` and answered from that count, so concurrent guesses
  each get their own number and the cap is exact; a right key asks ``peek``, so
  past the limit it is refused too and a refusal says nothing about a guess.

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
        # The store every rate limiter counts in (Redis unless overridden);
        # a process-memory store has no Redis to give this module.
        url = get_settings().rate_limit_storage_uri
        if not url or url.startswith("memory://"):
            return None
        # Short timeouts: this sits in front of every sign-in, and an
        # unreachable Redis must cost a moment, not the request.
        _client = Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
    return _client


def password_key(typed_email: str) -> str:
    return f"auth:login_fail:pw:{email_fingerprint(typed_email)}"


def mfa_key(user_id: int) -> str:
    return f"auth:login_fail:mfa:{user_id}"


def reset_key(typed_email: str, client_ip: str | None = None) -> str:
    """Reset-mail counter for an address as typed.

    With *client_ip* it counts what one caller asked for; without, what anyone
    did. The first stops one machine filling an inbox; the second is the ceiling
    for many machines, and is counted only for requests the first let through.
    """
    key = f"auth:reset_sent:{email_fingerprint(typed_email)}"
    return key if client_ip is None else f"{key}:{client_ip}"


def bot_key_key(client_ip: str) -> str:
    return f"auth:bot_key_fail:{client_ip}"


async def admit(
    key: str, *, limit: int | None = None, window: int | None = None
) -> int | None:
    """Count one attempt on *key*.

    Returns ``None`` to let it through, or the seconds until *key* may try
    again when it has used up *limit* attempts in the *window* — by default
    ``LOGIN_FAILURE_LIMIT`` in ``LOGIN_FAILURE_WINDOW_SECONDS``.
    """
    redis = _redis()
    if redis is None:
        return None
    s = get_settings()
    limit = s.LOGIN_FAILURE_LIMIT if limit is None else limit
    window = s.LOGIN_FAILURE_WINDOW_SECONDS if window is None else window
    try:
        count, ttl = await redis.eval(_COUNT_ATTEMPT, 1, key, window)
    except _REDIS_ERRORS:
        logger.warning("login_throttle_unavailable", op="admit")
        return None
    if int(count) <= limit:
        return None
    return int(ttl) if int(ttl) > 0 else window


async def peek(key: str, *, limit: int) -> bool:
    """Whether *key* has already used up *limit*, without counting anything."""
    redis = _redis()
    if redis is None:
        return False
    try:
        count = await redis.get(key)
    except _REDIS_ERRORS:
        logger.warning("login_throttle_unavailable", op="peek")
        return False
    return count is not None and int(count) >= limit


async def clear(key: str) -> None:
    """Forget *key*'s attempts — called once one succeeds."""
    redis = _redis()
    if redis is None:
        return
    try:
        await redis.delete(key)
    except _REDIS_ERRORS:
        logger.warning("login_throttle_unavailable", op="clear")
