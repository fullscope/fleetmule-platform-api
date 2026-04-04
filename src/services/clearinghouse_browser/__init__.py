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

try:
    from src.services.clearinghouse_browser.service import (
        ClearinghouseCheckResult,
        ClearinghouseCheckService,
        DriverInfo,
        PendingQueryResult,
    )

    _HAS_DEPS = True
except ImportError:
    _HAS_DEPS = False

    from dataclasses import dataclass

    @dataclass
    class DriverInfo:  # type: ignore[no-redef]
        """Stub — real class requires playwright/pyotp."""

        def __post_init__(self) -> None:
            raise RuntimeError(
                "DriverInfo requires playwright/pyotp. "
                "This code should only run on the clearinghouse worker."
            )

    @dataclass
    class ClearinghouseCheckResult:  # type: ignore[no-redef]
        """Stub — real class requires playwright/pyotp."""

        def __post_init__(self) -> None:
            raise RuntimeError(
                "ClearinghouseCheckResult requires playwright/pyotp. "
                "This code should only run on the clearinghouse worker."
            )

    @dataclass
    class PendingQueryResult:  # type: ignore[no-redef]
        """Stub — real class requires playwright/pyotp."""

        def __post_init__(self) -> None:
            raise RuntimeError(
                "PendingQueryResult requires playwright/pyotp. "
                "This code should only run on the clearinghouse worker."
            )


class _NotInstalledStub:
    """Lightweight stand-in when playwright/pyotp aren't installed."""

    def is_configured(self) -> bool:
        return False


_instance: ClearinghouseCheckService | _NotInstalledStub | None = None  # type: ignore[name-defined]


def get_clearinghouse_check() -> ClearinghouseCheckService | _NotInstalledStub:  # type: ignore[name-defined]
    global _instance
    if _instance is None:
        if _HAS_DEPS:
            _instance = ClearinghouseCheckService()
        else:
            _instance = _NotInstalledStub()
    return _instance


__all__ = [
    "ClearinghouseCheckResult",
    "ClearinghouseCheckService",
    "DriverInfo",
    "PendingQueryResult",
    "get_clearinghouse_check",
]
