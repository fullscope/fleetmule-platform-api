"""Compatibility shim — re-exports from fleetmule_core.services.mvr_service.base.

The implementation has moved to fleetmule-core (P2.5).
"""

from fleetmule_core.services.mvr_service.base import BaseMVRService, MvrOrderResult

__all__ = ["BaseMVRService", "MvrOrderResult"]
