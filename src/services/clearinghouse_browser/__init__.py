"""
FMCSA Clearinghouse browser check service.

Runs the full-query workflow on clearinghouse.fmcsa.dot.gov via
Playwright (headless Chromium). No official API exists for conducting
queries, so this browser-based flow is the only integration path.

Dependencies (playwright, pyotp) are optional — only installed in the
clearinghouse worker Docker image. Imports are lazy so the API container
can reference ``get_clearinghouse_check`` / ``is_configured`` without
crashing on missing packages.

Usage:
    from src.services.clearinghouse_browser import get_clearinghouse_check

    service = get_clearinghouse_check()
    result = await service.run_check(driver_info)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.services.clearinghouse_browser.service import (
        ClearinghouseCheckResult,
        ClearinghouseCheckService,
        DriverInfo,
    )

_instance: ClearinghouseCheckService | None = None


def get_clearinghouse_check() -> ClearinghouseCheckService:
    global _instance
    if _instance is None:
        from src.services.clearinghouse_browser.service import (
            ClearinghouseCheckService,
        )

        _instance = ClearinghouseCheckService()
    return _instance


__all__ = [
    "ClearinghouseCheckResult",
    "ClearinghouseCheckService",
    "DriverInfo",
    "get_clearinghouse_check",
]
