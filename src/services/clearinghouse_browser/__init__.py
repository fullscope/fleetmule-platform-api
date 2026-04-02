"""
FMCSA Clearinghouse browser check service.

Runs the full-query workflow on clearinghouse.fmcsa.dot.gov via
Playwright (headless Chromium). No official API exists for conducting
queries, so this browser-based flow is the only integration path.

Dependencies (playwright, pyotp) are optional — only installed in the
clearinghouse worker Docker image. When imported from the API container
(which only dispatches Celery tasks), a lightweight stub is returned
that always reports ``is_configured() == False``.

Usage:
    from src.services.clearinghouse_browser import get_clearinghouse_check

    service = get_clearinghouse_check()
    if service.is_configured():
        # dispatch celery task ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.services.clearinghouse_browser.service import (
        ClearinghouseCheckResult,
        ClearinghouseCheckService,
        DriverInfo,
    )


class _NotInstalledStub:
    """Lightweight stand-in when playwright/pyotp aren't installed."""

    def is_configured(self) -> bool:
        return False


_instance: ClearinghouseCheckService | _NotInstalledStub | None = None


def get_clearinghouse_check() -> ClearinghouseCheckService | _NotInstalledStub:
    global _instance
    if _instance is None:
        try:
            from src.services.clearinghouse_browser.service import (
                ClearinghouseCheckService,
            )

            _instance = ClearinghouseCheckService()
        except ImportError:
            _instance = _NotInstalledStub()
    return _instance


__all__ = [
    "ClearinghouseCheckResult",
    "ClearinghouseCheckService",
    "DriverInfo",
    "get_clearinghouse_check",
]
