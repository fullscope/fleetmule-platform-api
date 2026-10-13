"""Outbound HTTP for the connector engine.

Every URL that is fetched here, including each redirect hop, goes through the
core SSRF guard (``validate_connector_url``). Redirects are followed manually
for that reason, bodies are capped, and timeouts are short.

``make_client`` is the single seam tests patch to inject an
``httpx.MockTransport``.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urljoin

import httpx
import structlog
from fleetmule_core.services.mcp_connector_service import (
    ConnectorValidationError,
    validate_connector_url,
)

from src.services.connectors.errors import DiscoveryError
from src.settings import get_settings

logger = structlog.get_logger(__name__)

HTTP_TIMEOUT_SECONDS = 10.0
MAX_BODY_BYTES = 512 * 1024
MAX_REDIRECTS = 3


def allow_insecure() -> bool:
    """Dev/test may use plain-http local servers; prod/staging never."""
    return get_settings().ENV not in ("prod", "staging")


def make_client(timeout: float = HTTP_TIMEOUT_SECONDS) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, follow_redirects=False)


async def guard_url(url: str) -> str:
    """SSRF-validate *url* (https only outside dev), returning it stripped."""
    try:
        await validate_connector_url(url, allow_insecure=allow_insecure())
    except ConnectorValidationError as e:
        raise DiscoveryError(f"unsafe url {url!r}: {e}") from e
    return url.strip()


async def request(
    method: str,
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
    **kwargs: Any,
) -> httpx.Response:
    """One guarded request, following up to ``MAX_REDIRECTS`` validated hops."""
    current = await guard_url(url)
    async with make_client(timeout) as client:
        for _ in range(MAX_REDIRECTS + 1):
            try:
                response = await client.request(method, current, **kwargs)
            except httpx.HTTPError as e:
                raise DiscoveryError(f"request to {current} failed: {e}") from e
            if response.is_redirect and "location" in response.headers:
                current = await guard_url(
                    urljoin(current, response.headers["location"])
                )
                continue
            if len(response.content) > MAX_BODY_BYTES:
                raise DiscoveryError(f"response from {current} too large")
            return response
    raise DiscoveryError(f"too many redirects fetching {url}")


async def get_json(url: str) -> dict[str, Any] | None:
    """GET *url* as a JSON object; ``None`` for 404/non-JSON/non-object."""
    response = await request("GET", url, headers={"Accept": "application/json"})
    if response.status_code != 200:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
