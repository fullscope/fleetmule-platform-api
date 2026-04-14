"""Compatibility shim — re-exports from fleetmule_core.services.mvr_service.

The implementation has moved to fleetmule-core (P2.5).
All existing imports of ``from src.services.mvr_service import get_mvr_service``
continue to work unchanged.
"""

from fleetmule_core.services.mvr_service import (
    BaseMVRService,
    MvrOrderResult,
    TazWorksMVRService,
    get_mvr_service,
    get_tazworks_mvr_service,
)

__all__ = [
    "BaseMVRService",
    "MvrOrderResult",
    "TazWorksMVRService",
    "get_mvr_service",
    "get_tazworks_mvr_service",
]
