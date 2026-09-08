"""Motive REST client that sends ``X-API-Key`` (pinned core still uses Bearer)."""

from __future__ import annotations

import httpx
from fleetmule_core.integrations.motive.motive_service import (
    MotiveApiError,
    MotiveAuthError,
)
from fleetmule_core.integrations.motive.motive_service import (
    get_motive_service as _core_get_motive_service,
)
from fleetmule_core.services import motive_credential_service

_TIMEOUT_SECONDS = 30
_KEY_WEBHOOK_ENABLED = "motive_webhook_enabled"


def write_webhook_enabled(integration, enabled: bool | None) -> None:
    """Persist Motive's reported enabled flag even when pinned core ignores it."""
    if enabled is None:
        return
    settings = dict(integration.settings or {})
    settings[_KEY_WEBHOOK_ENABLED] = bool(enabled)
    integration.settings = settings


def is_webhook_registered(integration) -> bool:
    """True only when a webhook id exists and Motive did not leave it disabled."""
    if not motive_credential_service.get_webhook_id(integration):
        return False
    return (integration.settings or {}).get(_KEY_WEBHOOK_ENABLED) is not False


def get_motive_service():
    """Return a Motive client whose REST calls use ``X-API-Key``."""
    svc = _core_get_motive_service()
    if getattr(svc, "_fm_api_key_rest", False):
        return svc

    async def _request(
        api_key: str,
        method: str,
        endpoint: str,
        params: dict | None = None,
        quiet_auth_errors: bool = False,
    ) -> dict:
        url = f"{svc.base_url}{endpoint}"
        headers = {"X-API-Key": api_key, "Accept": "application/json"}
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            try:
                response = await client.request(
                    method, url, headers=headers, params=params
                )
                response.raise_for_status()
                return response.json() if response.content else {}
            except httpx.HTTPStatusError as exc:
                # fetch_company uses quiet_auth_errors so a 401 there is
                # "no company name", not a bad key.
                if quiet_auth_errors and exc.response.status_code in (401, 403):
                    raise
                if exc.response.status_code in (401, 403):
                    raise MotiveAuthError(
                        f"Motive rejected the request (HTTP {exc.response.status_code})"
                    ) from exc
                raise MotiveApiError(
                    f"Motive API returned HTTP {exc.response.status_code}"
                ) from exc
            except httpx.RequestError as exc:
                raise MotiveApiError(str(exc)) from exc

    svc._request = _request  # type: ignore[method-assign]
    svc._fm_api_key_rest = True
    return svc
