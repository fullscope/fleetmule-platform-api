"""Environment lookups for catalog-declared env names.

The core catalog names env vars (``APP_SLACK_OAUTH_CLIENT_ID``,
``APP_GOOGLE_MAPS_MCP_API_KEY``) but ``.env`` files are read by pydantic
settings, not copied into ``os.environ``. ``connector_env`` therefore overlays
the matching ``Settings`` fields on ``os.environ`` so both deployment styles
resolve.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from src.services.connectors.errors import ConnectorUnavailable
from src.settings import get_settings

_PREFIX = "APP_"


def env_value(name: str) -> str:
    """Value of env var *name* (``APP_X``), falling back to ``Settings.X``."""
    if not name:
        return ""
    direct = os.environ.get(name, "")
    if direct:
        return direct
    if name.startswith(_PREFIX):
        value = getattr(get_settings(), name[len(_PREFIX) :], "")
        if hasattr(value, "get_secret_value"):
            value = value.get_secret_value()
        if isinstance(value, str):
            return value
    return ""


def connector_env(names: tuple[str, ...] | None = None) -> Mapping[str, str]:
    """Mapping suitable for ``connector_availability(defn, env)``."""
    if names is None:
        from fleetmule_core.connectors.catalog import list_connectors  # noqa: PLC0415

        found: list[str] = []
        for defn in list_connectors():
            if defn.oauth:
                found += [defn.oauth.client_id_env, defn.oauth.client_secret_env]
            if defn.platform_key_env:
                found.append(defn.platform_key_env)
        names = tuple(n for n in found if n)
    return {name: env_value(name) for name in names}


def api_base() -> str:
    """Public base URL of this API.

    Empty outside dev/test is a misconfiguration that would register a
    ``localhost`` redirect URI with every vendor, so it fails loudly there.
    """
    settings = get_settings()
    if not settings.API_BASE_URL and settings.ENV in ("prod", "staging"):
        raise ConnectorUnavailable("APP_API_BASE_URL is not set")
    return (settings.API_BASE_URL or f"http://localhost:{settings.API_PORT}").rstrip(
        "/"
    )


def generic_redirect_uri(slug: str) -> str:
    """The callback registered at vendors: ``{API_BASE}/api/v1/connectors/{slug}/callback``."""
    return f"{api_base()}/api/v1/connectors/{slug}/callback"
