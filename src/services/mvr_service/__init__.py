"""
Multi-provider MVR (Motor Vehicle Record) screening service.

The active provider is controlled by the ``APP_MVR_DEFAULT_PROVIDER``
setting (default: ``"tazworks"``).

To add a new provider:
1. Create ``<provider>_provider.py`` implementing ``BaseMVRService``.
2. Add a ``<Provider>Config`` nested model to ``ThirdPartySettings``.
3. Add a singleton getter below and an ``elif`` branch in ``get_mvr_service()``.
4. Set ``APP_MVR_DEFAULT_PROVIDER=<provider>`` in the environment.
"""

from __future__ import annotations

from src.services.mvr_service.base import BaseMVRService, MvrOrderResult
from src.services.mvr_service.tazworks_provider import TazWorksMVRService
from src.settings.settings import get_settings

# ------------------------------------------------------------------
# Singletons
# ------------------------------------------------------------------
_tazworks_instance: TazWorksMVRService | None = None


def get_tazworks_mvr_service() -> TazWorksMVRService:
    global _tazworks_instance
    if _tazworks_instance is None:
        _tazworks_instance = TazWorksMVRService()
    return _tazworks_instance


def get_mvr_service() -> BaseMVRService:
    """Return the active MVR provider based on ``mvr_default_provider`` setting."""
    provider = get_settings().mvr_default_provider.lower()
    if provider == "tazworks":
        return get_tazworks_mvr_service()
    # Future providers:
    # elif provider == "sambasafety":
    #     return get_sambasafety_mvr_service()
    return get_tazworks_mvr_service()  # safe default


__all__ = [
    "BaseMVRService",
    "MvrOrderResult",
    "TazWorksMVRService",
    "get_mvr_service",
    "get_tazworks_mvr_service",
]
