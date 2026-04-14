"""Compatibility shim — re-exports from fleetmule_core.services.telegram_share_service.

The implementation has moved to fleetmule-core (P2.5).
All existing imports continue to work unchanged.
"""

from fleetmule_core.services.telegram_share_service import (
    TelegramShareResult,
    TelegramShareService,
)

__all__ = ["TelegramShareResult", "TelegramShareService"]
