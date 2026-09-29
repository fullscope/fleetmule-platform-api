"""Shared in-memory test doubles."""

from __future__ import annotations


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

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.kv:
            return None
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def delete(self, key):
        self.kv.pop(key, None)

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
