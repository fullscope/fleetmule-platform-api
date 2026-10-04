"""Close ``orderfail:*`` tasks the old ``passed=False`` trigger opened wrongly.

Before P4R-02 the ``order_failed_task`` handler fired on every screening result
with ``passed=False`` — which is a *flagged* result, not a failed order. Seeding
never rewrites existing trigger rows, so the handler was fixed instead and this
routine removes the tasks it already opened.

**Scoped to the legacy shape, so it is safe to run on every startup** (P4R-12).
That handler fired on events that carried no ``reason_code``, so every task it
opened has the key ``orderfail:{driver}:{screening}:unspecified``. The real
``screening_order_failed`` events P4R-12 emits always carry a reason code
(``cancelled``, ``provider_error``, ``ttl_expiry`` ...), so their tasks have a
different key and are never candidates here - without that scope this routine
would close legitimate tasks on every deploy.

Of the legacy-shaped tasks, one is kept when the driver's matching screening
really is in a failed state: the same statuses ``screening_order_failed`` is
emitted for (MVR ``error`` / ``cancelled``, PSP ``error``, Clearinghouse
``error``). Anything we cannot judge (unknown screening type, key not in the
expected shape, driver gone) is left open: closing a task we do not understand
is worse than leaving one.

Idempotent: it only ever closes open agent tasks, so a second run finds nothing.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.driver import ClearinghouseSubmissionStatus, Driver
from fleetmule_core.models.task import Task, TaskCreatedSource
from fleetmule_core.services import agent_task_service
from fleetmule_core.services.task_autoclose_service import OPEN_STATUSES
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()

PREFIX = "orderfail:"
#: The reason segment of a key written when the event carried no reason code -
#: i.e. by the old ``passed=False`` trigger. See the module docstring.
LEGACY_REASON = "unspecified"
#: MVR statuses that mean the order failed (the ones P4R-12 emits for).
MVR_FAILED_STATUSES = frozenset({"error", "cancelled"})
CLOSE_REASON = "Closed: result was flagged, not a failed order"


def _in_error_state(driver: Driver, screening_type: str) -> bool | None:
    """True/False when we can tell, None when we cannot."""
    kind = screening_type.strip().lower()
    if kind == "mvr":
        return (driver.mvr_status or "").lower() in MVR_FAILED_STATUSES
    if kind == "psp":
        return (driver.psp_status or "").lower() == "error"
    if kind in {"clearinghouse", "clearinghouse_limited"}:
        return driver.clearinghouse_submission_status == (
            ClearinghouseSubmissionStatus.error
        )
    return None


async def close_misfired_order_failed_tasks(db: AsyncSession) -> int:
    """Close open ``orderfail:*`` agent tasks whose screening is not in error.

    Flushes only; the caller commits. Returns how many tasks were closed.
    """
    rows = (
        await db.exec(
            select(Task.client_id, Task.ai_dedup_key).where(
                Task.created_source == TaskCreatedSource.ai_agent,
                col(Task.status).in_(OPEN_STATUSES),
                col(Task.ai_dedup_key).like(f"{PREFIX}%"),
            )
        )
    ).all()

    stale: dict[int, list[str]] = {}
    for client_id, key in rows:
        # orderfail:{driver_id}:{screening_type}:{reason}
        parts = (key or "").split(":", 3)
        if len(parts) != 4 or not parts[1].isdigit():
            continue
        if parts[3] != LEGACY_REASON:
            # A real failure's task (it names why). Never ours to close.
            continue
        driver = await db.get(Driver, int(parts[1]))
        if driver is None or driver.client_id != client_id:
            continue
        if _in_error_state(driver, parts[2]) is False:
            stale.setdefault(client_id, []).append(key)

    closed = 0
    for client_id, keys in stale.items():
        closed += len(
            await agent_task_service.close_by_keys(
                db, client_id=client_id, keys=keys, reason=CLOSE_REASON
            )
        )
    logger.info("order_failed_cleanup_complete", closed=closed)
    return closed
