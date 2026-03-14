"""
Multi-provider PSP (Pre-Employment Screening Program) screening service.

The active provider is controlled by the ``APP_PSP_DEFAULT_PROVIDER``
setting (default: ``"fmcsa"``).

To add a new provider:
1. Create ``<provider>_provider.py`` implementing ``BasePSPService``.
2. Add a ``<Provider>Config`` nested model to ``ThirdPartySettings``.
3. Add a singleton getter below and an ``elif`` branch in ``get_psp_service()``.
4. Set ``APP_PSP_DEFAULT_PROVIDER=<provider>`` in the environment.
"""

from __future__ import annotations

from src.services.psp_service.base import BasePSPService, PspOrderResult
from src.services.psp_service.fmcsa_provider import FmcsaPSPService
from src.settings.settings import get_settings

# ------------------------------------------------------------------
# Singletons
# ------------------------------------------------------------------
_fmcsa_instance: FmcsaPSPService | None = None


def get_fmcsa_psp_service() -> FmcsaPSPService:
    global _fmcsa_instance
    if _fmcsa_instance is None:
        _fmcsa_instance = FmcsaPSPService()
    return _fmcsa_instance


def get_psp_service() -> BasePSPService:
    """Return the active PSP provider based on ``psp_default_provider`` setting."""
    provider = get_settings().psp_default_provider.lower()
    if provider == "fmcsa":
        return get_fmcsa_psp_service()
    # Future providers:
    # elif provider == "other":
    #     return get_other_psp_service()
    return get_fmcsa_psp_service()  # safe default


__all__ = [
    "BasePSPService",
    "FmcsaPSPService",
    "PspOrderResult",
    "get_fmcsa_psp_service",
    "get_psp_service",
]
