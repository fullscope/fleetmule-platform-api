"""Compatibility shim — re-exports from fleetmule_core.services.mvr_service.

The implementation has moved to fleetmule-core (P2.5).
"""

from fleetmule_core.services.mvr_service.tazworks_provider import TazWorksMVRService

__all__ = ["TazWorksMVRService"]
