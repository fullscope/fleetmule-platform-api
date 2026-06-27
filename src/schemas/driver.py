"""Driver schemas — re-exported from fleetmule-core."""

from fleetmule_core.schemas.driver import (  # noqa: F401
    CandidateListItem,
    CDLScanResult,
    DriverCreate,
    DriverListItem,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
)

from src.schemas.billing import BalanceAlert


class ScreeningRunResult(DriverRead):
    """A driver record returned by a screening run (MVR / PSP), plus an optional
    inline balance alert when the run pushed the carrier-owner's prepaid balance
    negative.  Shape is backward-compatible with :class:`DriverRead` — every
    driver field stays at the top level; ``balance_alert`` is simply added.
    """

    balance_alert: BalanceAlert | None = None
