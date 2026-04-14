"""Compatibility shim — re-exports from fleetmule_core.services.psp_service.base.

The implementation has moved to fleetmule-core (P2.5).
"""

from fleetmule_core.services.psp_service.base import BasePSPService, PspOrderResult

__all__ = ["BasePSPService", "PspOrderResult"]
