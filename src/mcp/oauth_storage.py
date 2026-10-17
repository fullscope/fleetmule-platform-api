"""Where the MCP OAuth proxy keeps its state, encrypted.

FastMCP's OAuth proxy stores the Claude Desktop connectors' state in its
``client_storage``: client registrations, the upstream Google tokens, pending
authorization codes and transactions, and the mapping from the tokens it
issues to Google's. It encrypts that storage only when it builds the store
itself, which it cannot do here: the store is Redis so every ECS task sees
the same registrations. So the Redis store is wrapped in a
``FernetEncryptionWrapper`` before it is handed over (ENG-1082).

The key is derived from ``APP_ENCRYPTION_KEY`` under a salt of its own, so
every task derives the same one and it is never the key that protects the
database columns. Rotating ``APP_ENCRYPTION_KEY`` therefore also makes the
stored OAuth state unreadable. An entry that does not decrypt reads as
missing, as in the store FastMCP builds itself, so connectors register and
sign in again rather than getting a 500 on every OAuth request.

The wrapper returns an entry without its encryption marker as it is, so
entries written before it was installed stay readable but stay plaintext.
:func:`encrypt_stored_entries` rewrites them; the API runs it at startup.
"""

from __future__ import annotations

from dataclasses import dataclass

from cryptography.fernet import Fernet
from fastmcp.server.auth.jwt_issuer import derive_jwt_key
from key_value.aio.stores.redis import RedisStore
from key_value.aio.wrappers.encryption import FernetEncryptionWrapper
from redis.asyncio import Redis as AsyncRedis

_KEY_SALT = "fleetmule-mcp-oauth-storage"

#: Every collection FastMCP's OAuth proxy writes is named ``mcp-…``, and
#: ``RedisStore`` keys an entry ``<collection>::<key>``. Nothing else in this
#: Redis (Celery, throttles, caches) is spelled that way.
_STORED_ENTRY_PATTERN = "mcp-*::*"
_COMPOUND_SEPARATOR = "::"

#: What ``FernetEncryptionWrapper`` puts in an entry it encrypted.
_ENCRYPTED_MARKER = "__encrypted_data__"


@dataclass(frozen=True)
class McpOAuthStorage:
    redis: AsyncRedis
    store: FernetEncryptionWrapper


def storage_fernet(encryption_key: str) -> Fernet:
    """The OAuth store's key, derived from ``APP_ENCRYPTION_KEY``."""
    if not encryption_key:
        raise RuntimeError(
            "APP_ENCRYPTION_KEY must be set when MCP OAuth is on (MCP_BASE_URL): "
            "the OAuth proxy's Redis state is encrypted with a key derived from it."
        )
    return Fernet(derive_jwt_key(high_entropy_material=encryption_key, salt=_KEY_SALT))


def build_mcp_oauth_storage(
    redis_url: str | None, encryption_key: str
) -> McpOAuthStorage:
    """The Redis client and the encrypted store the OAuth proxy writes through."""
    # Build the client ourselves via `Redis.from_url()` and inject it with
    # `client=` rather than passing `url=` to `RedisStore`: RedisStore's `url=`
    # path parses host/port/user/pass but never the scheme, so a `rediss://`
    # URL silently connects in plaintext and hangs forever against a TLS-only
    # endpoint (e.g. ElastiCache with transit encryption). Explicit socket
    # timeouts make `/mcp/register` and `/mcp/authorize` fail fast (5xx)
    # instead of hanging when Redis is unreachable.
    #
    # decode_responses=True is REQUIRED: RedisStore reads via `client.get()`
    # and checks `isinstance(redis_response, str)` before deserializing. With
    # raw `bytes` that check fails and the read returns None, so get_client()
    # never finds a client register_client() just wrote: "Client ID '<id>' is
    # not registered with this server" on every /mcp/authorize.
    redis = AsyncRedis.from_url(
        redis_url or "redis://localhost:6379/0",
        socket_connect_timeout=5,
        socket_timeout=5,
        decode_responses=True,
    )
    store = FernetEncryptionWrapper(
        key_value=RedisStore(client=redis, default_collection="mcp_oauth_clients"),
        fernet=storage_fernet(encryption_key),
        raise_on_decryption_error=False,
    )
    return McpOAuthStorage(redis=redis, store=store)


async def encrypt_stored_entries(storage: McpOAuthStorage) -> int:
    """Re-store every plaintext entry through the encrypted store.

    Covers what was written before the store was encrypted, and what a task
    still on the old code wrote before this pass ran; the next deploy's pass
    catches anything written after. Each entry keeps the time it had left. Returns how many were rewritten; a second run
    rewrites none.

    Not atomic per entry: a write landing between the read and the re-store
    is overwritten with what was read. The only entries the proxy rewrites in
    place are upstream token sets on refresh, and the set read still carries
    the refresh token Google does not rotate, so the cost is one more refresh.
    """
    plain = storage.store.key_value
    rewritten = 0
    async for compound in storage.redis.scan_iter(
        match=_STORED_ENTRY_PATTERN, count=500
    ):
        collection, _, key = compound.partition(_COMPOUND_SEPARATOR)
        value, ttl = await plain.ttl(key=key, collection=collection)
        if value is None or _ENCRYPTED_MARKER in value:
            continue
        await storage.store.put(key=key, value=value, collection=collection, ttl=ttl)
        rewritten += 1
    return rewritten
