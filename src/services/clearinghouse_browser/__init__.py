"""
FMCSA Clearinghouse browser check service.

Runs the full-query workflow on clearinghouse.fmcsa.dot.gov via
Playwright (headless Chromium). No official API exists for conducting
queries, so this browser-based flow is the only integration path.

Usage:
    from src.services.clearinghouse_browser import get_clearinghouse_check

    service = get_clearinghouse_check()
    result = await service.run_check(driver_info)
"""

from __future__ import annotations

from src.services.clearinghouse_browser.service import (
    ClearinghouseCheckResult,
    ClearinghouseCheckService,
    DriverInfo,
)

_instance: ClearinghouseCheckService | None = None


def get_clearinghouse_check() -> ClearinghouseCheckService:
    global _instance
    if _instance is None:
        _instance = ClearinghouseCheckService()
    return _instance


__all__ = [
    "ClearinghouseCheckResult",
    "ClearinghouseCheckService",
    "DriverInfo",
    "get_clearinghouse_check",
]
