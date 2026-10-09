"""Shared in-memory test doubles."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from redis.exceptions import RedisError


class FakeRedis:
    """Async stand-in covering the Redis surface the job store uses.

    Shared by the store's own tests and the worker's so both halves of the
    background-job flow can be driven against one instance — a job written
    by the store is then read by the worker exactly as it would be in
    production, instead of each side agreeing with its own hand-built dict.
    """

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key):
        return self.kv.get(key)

    async def mget(self, keys):
        return [self.kv.get(k) for k in keys]

    async def set(self, key, value, ex=None, nx=False, xx=False, keepttl=False):
        exists = key in self.kv
        if (nx and exists) or (xx and not exists):
            return None
        self.kv[key] = value
        # As Redis does: a plain SET clears the expiry unless asked to keep it.
        if ex is not None:
            self.ttls[key] = ex
        elif not keepttl:
            self.ttls.pop(key, None)
        return True

    async def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += self.kv.pop(key, None) is not None
            self.ttls.pop(key, None)
        return removed

    async def sadd(self, key, member):
        self.sets.setdefault(key, set()).add(member)

    async def srem(self, key, *members):
        for member in members:
            self.sets.get(key, set()).discard(member)

    async def smembers(self, key):
        return set(self.sets.get(key, set()))

    async def expire(self, key, ttl):
        self.ttls[key] = ttl

    async def aclose(self):
        pass


class FakeS3:
    """The ``S3Service`` calls the MCP file bridge and the upload routes make.

    Same parameter names as the real service, because the routes call it by
    keyword.
    """

    bucket_name = "test-bucket"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_uploads = False
        self.s3_client = _FakeS3Client(self)

    def upload_file(
        self, file_content, object_name, content_type, content_disposition=None
    ):
        if self.fail_uploads:
            return False
        self.objects[object_name] = file_content
        return True

    def download_file(self, object_name):
        return self.objects.get(object_name)


class _FakeS3Client:
    def __init__(self, owner: FakeS3) -> None:
        self.owner = owner

    def delete_object(self, Bucket, Key):  # noqa: N803 — boto3's spelling
        self.owner.objects.pop(Key, None)


class FailingRedis(FakeRedis):
    """Fails the way redis-py does: naming the host it could not reach."""

    async def get(self, key):
        raise RedisError("Error 111 connecting to redis.internal:6379.")

    async def set(self, *args, **kwargs):
        raise RedisError("Error 111 connecting to redis.internal:6379.")


@contextmanager
def signed_in_to_mcp(claims: dict[str, Any]) -> Iterator[None]:
    """Run MCP tool calls as the caller a verified token with ``claims`` names.

    Sets the context var FastMCP's ``get_access_token`` falls back to outside an
    HTTP request, which is what an in-memory ``fastmcp.Client`` call is.
    """
    from fastmcp.server.dependencies import AccessToken
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

    token = AccessToken(token="t", client_id="claude", scopes=["openid"], claims=claims)
    reset = auth_context_var.set(AuthenticatedUser(token))
    try:
        yield
    finally:
        auth_context_var.reset(reset)


@contextmanager
def ingest_on_mocked_session(message: Any) -> Iterator[Any]:
    """Run inbound ingest against a mocked session, finishing ``message``.

    ``finish_ingest`` re-reads the stored message under a row lock before each
    step it owes; a mocked session has no row to return. Yields a
    ``MessageBuilder.create`` double that stores the attributes it is given on
    ``message`` — including the steps it is created owing — and the re-read
    returns that same ``message``, so the steps run as they would on a real
    row. Patch ``MessageBuilder.create`` with the double.
    """
    from unittest.mock import AsyncMock, patch

    async def _create(**kwargs):
        message.content_attributes = dict(kwargs.get("content_attributes") or {})
        return message

    async def _lock(_db, _message_id):
        return message

    with patch(
        "src.services.unifiedchat_service.ingest_completion._lock",
        AsyncMock(side_effect=_lock),
    ):
        yield AsyncMock(side_effect=_create)
