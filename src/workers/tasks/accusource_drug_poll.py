"""Celery task: catch AccuSource drug tests whose final webhook never landed.

AccuSource's webhooks are the normal path (``webhooks.py``), and they do not
always arrive: AccuSource sends no ``drug_report_ready`` when the report fails
to generate, and a delivery we answered 200 is never retried even if the
background task that processed it died in a deploy. Without this, such a test
reads "in progress" forever. Each pass reads every open AccuSource drug order
(``GET /api/v2/profile/{id}``, at most hourly per order) and hands it to
``accusource_drug_tracking.reconcile`` — the same function the webhooks and the
refresh route call, so the three never disagree about what a status means.

Default (``celery``) queue: pure ``httpx`` and DB, no browser, no agent work —
so it stays off ``permits``/``clearinghouse`` and out of ``AGENT_TASK_GLOBS``,
like ``starpoint_mvr_poll``. Registered in ``celery_app.py``'s
``app.conf.include`` and ``beat_schedule``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.driver import Driver
from sqlmodel import select

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

LOCK_KEY = "accusource:drug:poll:lock"
# Above time_limit (480s), below the 1800s schedule.
LOCK_TTL_SECONDS = 540

#: A fresh order gets this long for its webhooks before the first read.
FIRST_POLL_AFTER = timedelta(minutes=30)
#: How often one open order is read.
POLL_INTERVAL = timedelta(hours=1)
#: Past this an order is left alone: a drug test that has not resulted in six
#: weeks needs a person, not another read.
MAX_AGE = timedelta(days=42)
#: A ceiling on one pass's AccuSource calls.
MAX_ORDERS_PER_PASS = 200


def _json_text(*keys: str):
    """Text of a JSON object path on ``Driver.drug_test_notes`` (SQLite + PG)."""
    node = Driver.drug_test_notes
    for key in keys:
        node = node[key]
    return node.as_string()


@app.task(
    name="src.workers.tasks.accusource_drug_poll.poll_accusource_drug_orders",
    soft_time_limit=420,
    time_limit=480,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def poll_accusource_drug_orders() -> None:
    """Read open AccuSource drug orders and finish the ones that are done.

    A Redis lock keeps two passes (a rolling deploy) from overlapping.
    """
    import redis

    from src.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("accusource_drug_poll_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5)
    try:
        if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
            logger.info("accusource_drug_poll_skipped_locked")
            return
        try:
            run_async(_poll_accusource_drug_orders())
        finally:
            try:
                r.delete(LOCK_KEY)
            except Exception:
                logger.debug(
                    "redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True
                )
    finally:
        r.close()


def is_due(notes: dict, now: datetime) -> bool:
    """Whether an open order's notes say it should be read this pass."""
    from src.services.accusource_drug_tracking import parse_instant, tracking_block

    ordered_at = parse_instant(notes.get("ordered_at"))
    if ordered_at is None or now - ordered_at < FIRST_POLL_AFTER:
        return False
    if now - ordered_at > MAX_AGE:
        return False
    block = tracking_block(notes)
    if block.get("outcome"):
        return False
    checked_at = parse_instant(block.get("checked_at"))
    return checked_at is None or now - checked_at >= POLL_INTERVAL


async def _poll_accusource_drug_orders() -> None:
    from fleetmule_core.integrations.accusource import (
        AccuSourceCredentialsError,
        build_accusource_client,
    )

    from src.services import accusource_drug_tracking as drug_tracking

    now = datetime.now(UTC)
    polled = advanced = 0
    async with get_async_db_with_factory() as (_unused_session, session_factory):
        # Phase 1 — which orders are due, in one short session.
        async with session_factory() as db:
            result = await db.exec(
                select(Driver).where(
                    Driver.drug_test_status.in_(["scheduled", "pending"]),
                    _json_text("provider") == "accusource",
                    _json_text("profile_id").is_not(None),
                )
            )
            due = [
                (d.id, d.client_id, str((d.drug_test_notes or {})["profile_id"]))
                for d in result.all()
                if is_due(dict(d.drug_test_notes or {}), now)
            ]
        if not due:
            logger.info("accusource_drug_poll_nothing_due")
            return
        if len(due) > MAX_ORDERS_PER_PASS:
            logger.info("accusource_drug_poll_order_cap_reached", due=len(due))
            due = due[:MAX_ORDERS_PER_PASS]

        # Phase 2 — one AccuSource client per carrier; each read happens
        # outside any session, and each write gets a short one of its own.
        clients: dict[int, object | None] = {}
        for driver_id, client_id, pid in due:
            if client_id not in clients:
                try:
                    async with session_factory() as creds_db:
                        clients[client_id] = await build_accusource_client(
                            creds_db, client_id
                        )
                except AccuSourceCredentialsError as exc:
                    logger.info(
                        "accusource_drug_poll_carrier_skipped_no_creds",
                        client_id=client_id,
                        error=str(exc),
                    )
                    clients[client_id] = None
            as_client = clients[client_id]
            if as_client is None:
                continue

            try:
                live = await drug_tracking.fetch_drug_orders(as_client, pid)
                async with session_factory() as db:
                    driver = await db.get(Driver, driver_id)
                    # Re-checked on the fresh row: a webhook or a person may
                    # have moved it while the read was in flight.
                    if (
                        driver is None
                        or driver.drug_test_status not in ("scheduled", "pending")
                        or str((driver.drug_test_notes or {}).get("profile_id")) != pid
                    ):
                        continue
                    outcome = await drug_tracking.reconcile(
                        db, driver, as_client, source="poll", live=live
                    )
                if outcome.advanced:
                    advanced += 1
            except Exception:
                logger.error(
                    "accusource_drug_poll_driver_failed",
                    driver_id=driver_id,
                    client_id=client_id,
                    exc_info=True,
                )
            finally:
                polled += 1

    logger.info("accusource_drug_poll_summary", polled=polled, advanced=advanced)
