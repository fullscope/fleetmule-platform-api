"""Recording ``screening_order_failed`` from the api's order paths (P4R-12).

The event itself, its payload rules and its idempotency live in
``fleetmule_core.services.screening_order_failure``. This is the api's thin
wrapper, and it exists for three reasons:

* **Best effort, in a savepoint.** Recording that an order failed must never be
  what makes the failure path itself fail - the webhook still has to answer, the
  poll still has to move on to the next driver.
* **It commits.** Every caller here sits at the end of a request or task that
  does not commit what it flushed (workers get a bare session; the order routes
  answer an error and close the session). An event that is flushed and not
  committed is an event that never happened.
* **The pin window.** This lands before the pin carries the core module, and
  ``ModuleNotFoundError`` there must degrade to "no event" rather than turn a
  provider webhook into a 500. Anything else propagates into the caller's own
  handling, which logs it.

The ENG-952 licence-mismatch refusal is deliberately **not** routed through
here: it is a refusal before ordering, and has its own event
(``screening_order_refused``, H-062).
"""

from __future__ import annotations

from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()


def _name(driver: Any) -> str | None:
    name = f"{driver.first_name or ''} {driver.last_name or ''}".strip()
    return name or None


async def record_order_failed(
    db: AsyncSession,
    driver: Any,
    *,
    screening_type: str,
    reason_code: str,
    provider: str | None,
    order_ref: str | None = None,
    actor_user_id: int | None = None,
    commit: bool = True,
) -> bool:
    """Emit ``screening_order_failed`` for *driver*. ``True`` if a row was written.

    ``False`` for "already recorded" (same *order_ref*), for a core without the
    event, and for any failure to record (logged).
    """
    try:
        from fleetmule_core.services.screening_order_failure import (
            record_order_failure,
        )
    except ModuleNotFoundError:
        logger.warning(
            "screening_order_failed_unavailable",
            remedy="bump the fleetmule-core pin past the P4R-12 release",
        )
        return False

    # Locals first: after a rolled-back write every ORM attribute is a reload.
    client_id, driver_id, name = driver.client_id, driver.id, _name(driver)
    try:
        async with db.begin_nested():
            event = await record_order_failure(
                db,
                client_id=client_id,
                driver_id=driver_id,
                screening_type=screening_type,
                reason_code=reason_code,
                provider=provider,
                entity_name=name,
                order_ref=order_ref,
                actor_user_id=actor_user_id,
            )
        if commit:
            await db.commit()
    except Exception:
        logger.warning(
            "screening_order_failed_event_failed",
            driver_id=driver_id,
            screening_type=screening_type,
            reason_code=reason_code,
            exc_info=True,
        )
        return False
    return event is not None


async def record_order_failed_from_exception(
    db: AsyncSession,
    exc: BaseException,
    driver: Any,
    *,
    actor_user_id: int | None = None,
) -> bool:
    """Record the failure a core service tagged on *exc*, if it tagged one.

    The caller is about to answer an error, so the half-written state of the
    failed order is rolled back first and only the event is committed - the
    session is otherwise closed uncommitted and the event would go with it.
    """
    try:
        from fleetmule_core.services.screening_order_failure import (
            order_failure_of,
        )
    except ModuleNotFoundError:
        return False
    info = order_failure_of(exc)
    if info is None:
        return False
    # Read before the rollback expires the instance.
    client_id, driver_id, name = driver.client_id, driver.id, _name(driver)

    class _Ref:  # a driver stand-in that survives the rollback
        pass

    ref = _Ref()
    ref.client_id, ref.id, ref.first_name, ref.last_name = (
        client_id,
        driver_id,
        name,
        None,
    )
    await db.rollback()
    return await record_order_failed(
        db,
        ref,
        screening_type=info["screening_type"] or "",
        reason_code=info["reason_code"] or "",
        provider=info["provider"],
        actor_user_id=actor_user_id,
    )
