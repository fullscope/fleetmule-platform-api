"""Compatibility shim — re-exports from fleetmule_core.services.psp_service.

The implementation has moved to fleetmule-core (P2.5).
All existing imports of ``from src.services.psp_service import get_psp_service``
continue to work unchanged.
"""

from fleetmule_core.services.psp_service import (
    BasePSPService,
    FmcsaPSPService,
    PspOrderResult,
    get_fmcsa_psp_service,
    get_psp_service,
)

__all__ = [
    "BasePSPService",
    "FmcsaPSPService",
    "PspOrderResult",
    "get_fmcsa_psp_service",
    "get_psp_service",
]
