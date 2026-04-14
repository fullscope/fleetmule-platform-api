"""Compatibility shim — re-exports from fleetmule_core.services.pev_service.

The implementation has moved to fleetmule-core (P2.5).
All existing imports of ``from src.services.pev_service import pev_service``
continue to work unchanged.
"""

from fleetmule_core.services.pev_service import PevService, pev_service

__all__ = ["PevService", "pev_service"]
