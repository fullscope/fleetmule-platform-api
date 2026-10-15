"""FMCSA National Registry (NRCME) medical-examiner lookup — fm-api wiring.

The client and the rules live in ``fleetmule_core.integrations.nrcme``; this
module only supplies what core cannot read itself: the CapSolver key from
fm-api settings and the app's Redis for the shared search token.

The token carries no identity and is shared platform-wide (one Redis key,
``nrcme:token``), so there is no per-carrier credential here.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

from fleetmule_core.integrations.nrcme import (
    InMemoryTokenStore,
    MedicalExaminerVerification,
    NrcmeClient,
    RedisTokenStore,
    TokenStore,
    verify_medical_examiner,
)

from src.settings.settings import get_settings

#: Used only when Redis is not configured, so a process still reuses its token
#: across requests rather than paying a CapSolver solve per lookup.
_PROCESS_TOKEN_STORE = InMemoryTokenStore()


def _redis_client() -> Any | None:
    """A bounded ``redis.asyncio.Redis`` or ``None`` when Redis is unset.

    Same shape as ``screening_accounts._get_redis_client``; the caller
    ``aclose()``-s it.
    """
    settings = get_settings()
    if not settings.REDIS_URL:
        return None
    from redis.asyncio import Redis

    return Redis.from_url(
        settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5
    )


def _capsolver_api_key() -> str:
    return get_settings().CAPSOLVER_API_KEY.get_secret_value().strip()


@asynccontextmanager
async def nrcme_client() -> AsyncIterator[NrcmeClient]:
    """An ``NrcmeClient`` backed by the app's Redis token cache."""
    redis = _redis_client()
    store: TokenStore = (
        RedisTokenStore(redis) if redis is not None else _PROCESS_TOKEN_STORE
    )
    try:
        async with NrcmeClient(
            capsolver_api_key=_capsolver_api_key() or None,
            token_store=store,
        ) as client:
            yield client
    finally:
        if redis is not None:
            await redis.aclose()


async def verify_examiner(
    registry_number: str, *, exam_date: date | None = None
) -> MedicalExaminerVerification:
    """Look a National Registry number up (see core ``verify_medical_examiner``).

    Raises the core ``NrcmeError`` family unchanged; the endpoint maps them.
    """
    async with nrcme_client() as client:
        return await verify_medical_examiner(
            client, registry_number, exam_date=exam_date
        )
