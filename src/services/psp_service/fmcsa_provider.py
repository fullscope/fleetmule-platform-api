"""Compatibility shim — re-exports from fleetmule_core.services.psp_service.

The implementation has moved to fleetmule-core (P2.5).
"""

from fleetmule_core.services.psp_service.fmcsa_provider import FmcsaPSPService

__all__ = ["FmcsaPSPService"]
