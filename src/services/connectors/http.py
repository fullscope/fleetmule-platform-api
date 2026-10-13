"""Outbound HTTP for the connector engine.

Every URL fetched here goes through the core SSRF guard
(``validate_connector_url``).

Redirect policy (OAuth credentials must never be re-sent anywhere):

- ``request`` never follows redirects unless the caller opts in with
  ``follow_redirects=True``, and only a ``GET`` may opt in. Token, revocation
  and registration calls therefore never follow: a 3xx comes back as an
  ordinary non-2xx response and the caller treats it as a failure.
- Discovery ``GET`` s follow same-origin redirects only, each hop validated,
  with no userinfo in ``Location``.

Bodies are streamed and capped, and each request has an overall deadline on
top of httpx's per-phase timeouts.

``make_client`` is the single seam tests patch to inject an
``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urljoin, urlsplit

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
#: Hard ceiling for one request including body streaming (slow-drip defence).
REQUEST_DEADLINE_SECONDS = 20.0
MAX_BODY_BYTES = 512 * 1024
MAX_REDIRECTS = 3
_DROPPED_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}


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


def _origin(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.scheme.lower(), parts.netloc.lower()


async def _fetch_once(
    client: httpx.AsyncClient, method: str, url: str, **kwargs: Any
) -> httpx.Response:
    """One request, body streamed and capped, returned fully buffered."""
    async with client.stream(method, url, **kwargs) as response:
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            raise DiscoveryError(f"response from {url} too large")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                raise DiscoveryError(f"response from {url} too large")
        headers = [
            (k, v) for k, v in response.headers.items() if k not in _DROPPED_HEADERS
        ]
        return httpx.Response(
            response.status_code,
            headers=headers,
            content=bytes(body),
            request=response.request,
        )


async def request(
    method: str,
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
    follow_redirects: bool = False,
    **kwargs: Any,
) -> httpx.Response:
    """One guarded request. See the module docstring for the redirect policy."""
    if follow_redirects and method.upper() != "GET":
        raise ValueError("only GET requests may follow redirects")
    current = await guard_url(url)
    try:
        async with asyncio.timeout(REQUEST_DEADLINE_SECONDS):
            async with make_client(timeout) as client:
                for _ in range(MAX_REDIRECTS + 1):
                    try:
                        response = await _fetch_once(client, method, current, **kwargs)
                    except httpx.HTTPError as e:
                        raise DiscoveryError(f"request to {current} failed: {e}") from e
                    if not (
                        follow_redirects
                        and response.is_redirect
                        and "location" in response.headers
                    ):
                        return response
                    target = urljoin(current, response.headers["location"])
                    if urlsplit(target).username or urlsplit(target).password:
                        raise DiscoveryError("redirect target embeds credentials")
                    if _origin(target) != _origin(current):
                        raise DiscoveryError(
                            f"cross-origin redirect from {current} refused"
                        )
                    current = await guard_url(target)
    except TimeoutError as e:
        raise DiscoveryError(f"request to {url} timed out") from e
    raise DiscoveryError(f"too many redirects fetching {url}")


async def get_json(url: str) -> dict[str, Any] | None:
    """GET *url* as a JSON object; ``None`` for 404/non-JSON/non-object."""
    response = await request(
        "GET", url, headers={"Accept": "application/json"}, follow_redirects=True
    )
    if response.status_code != 200:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
