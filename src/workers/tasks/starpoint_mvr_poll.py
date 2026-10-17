"""Celery task: poll pending StarPoint MVR orders to completion.

StarPoint has no webhook — this poller **is** the completion path. It reuses
``complete_starpoint_mvr`` (``src/services/starpoint_mvr_completion.py``),
the same function ``refresh_mvr_status`` calls for a user-initiated poll, so
the two can never disagree about what a status row means.

Default (``celery``) queue, deliberately: the client is pure ``httpx``, no
browser, so it must not sit behind ``permits``/``clearinghouse`` — those are
single-slot browser queues, and a 10-minute poller behind an hour-limited
browser job would effectively never run. Registered in
``src/workers/celery_app.py``'s ``app.conf.include`` (there is no
autodiscovery) and its ``beat_schedule``, and deliberately left out of
``AGENT_TASK_GLOBS`` — it is DB + one HTTP session per carrier, not agent
work.

Import-guarded against the ``fleetmule-core`` pin window: StarPoint support
lands in the same core release as the screening-account vault (tickets
1-4), so ``_STARPOINT_MVR_IN_CORE`` mirrors the ``_SCREENING_ACCOUNTS_IN_CORE``
check in ``src/api/v1/api.py`` — same reasoning, same shape. Without it, a
worker started against an older pin would collect a ``ModuleNotFoundError``
on every single pass; with it, the task logs one line and does nothing,
survivable exactly like ``domain_event_relay``'s ``_outbox_available`` guard.
"""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.models.driver import Driver
from sqlmodel import select

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

LOCK_KEY = "starpoint:mvr:poll:lock"
# Above time_limit (480s), below the 600s schedule, per ticket 5.
LOCK_TTL_SECONDS = 540

# Cap the blast radius of a single pass: at most this many carriers get a
# fresh StarPoint session, and at most this many orders are polled overall,
# so one pass with a huge backlog cannot run indefinitely or hammer the
# portal. Both are generous relative to real StarPoint carrier counts today.
MAX_CARRIERS_PER_PASS = 25
MAX_ORDERS_PER_PASS = 200

# How long a driver's "last polled" marker is kept in Redis. Comfortably
# past the age-out ceiling (5 business days is at most 9 calendar days) so
# the marker never expires out from under a still-live order and causes an
# extra, harmless early poll.
_LAST_POLLED_TTL_SECONDS = 9 * 24 * 3600

#: Whether the pinned ``fleetmule-core`` carries the StarPoint MVR provider.
#: Ships in the same release as the screening-account vault (tickets 1-4).
_STARPOINT_MVR_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.mvr_service.starpoint_provider")
    is not None
)


@app.task(
    name="src.workers.tasks.starpoint_mvr_poll.poll_starpoint_mvr_orders",
    soft_time_limit=420,
    time_limit=480,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def poll_starpoint_mvr_orders() -> None:
    """Poll drivers with a pending StarPoint MVR order and complete them.

    Uses a Redis distributed lock to prevent overlapping passes (e.g. during
    a rolling deploy), mirroring ``clearinghouse_consent_poll``.
    """
    import redis

    from src.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("starpoint_mvr_poll_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5)
    try:
        if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
            logger.info("starpoint_mvr_poll_skipped_locked")
            return

        try:
            run_async(_poll_starpoint_mvr_orders())
        finally:
            try:
                r.delete(LOCK_KEY)
            except Exception:
                logger.debug(
                    "redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True
                )
    finally:
        r.close()


def _last_polled_key(driver_id: int) -> str:
    return f"starpoint:mvr:poll:last_polled:{driver_id}"


async def _get_last_polled_at(
    redis_client: Any | None, driver_id: int
) -> datetime | None:
    if redis_client is None:
        return None
    raw = await redis_client.get(_last_polled_key(driver_id))
    if not raw:
        return None
    text = raw.decode() if isinstance(raw, bytes) else raw
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


async def _set_last_polled_at(
    redis_client: Any | None, driver_id: int, when: datetime
) -> None:
    if redis_client is None:
        return
    await redis_client.set(
        _last_polled_key(driver_id), when.isoformat(), ex=_LAST_POLLED_TTL_SECONDS
    )


async def _age_out_starpoint_mvr(db, driver: Driver) -> None:
    """Stop polling an order past the 5-business-day ceiling.

    Writes a terminal ``error`` status (mirroring the TazWorks template's
    error/cancelled terminal write) and notifies the carrier directly —
    there is no AI review to run over an order that never produced a report.
    No refund: StarPoint is vendor-billed, so Fleetmule never held money to
    give back for this order.
    """
    from fleetmule_core.models.candidate import CandidateActivity
    from fleetmule_core.services.notification_service import notify_screening_complete

    driver.mvr_status = "error"
    driver.mvr_result = None
    driver.mvr_completed_at = datetime.now(UTC)
    await driver.save(db)

    activity = CandidateActivity(
        driver_id=driver.id,
        type="mvr_check_expired",
        description=(
            "StarPoint MVR order aged out after 5 business days without a "
            "Complete status. Re-order the MVR check."
        ),
        metadata_={
            "order_id": driver.mvr_order_id,
            "provider": "starpoint",
            "reason": "ttl_expiry",
        },
    )
    await activity.save(db)

    await notify_screening_complete(
        client_id=driver.client_id,
        candidate_id=driver.id,
        candidate_name=f"{driver.first_name} {driver.last_name}",
        screening_type="MVR",
        passed=False,
        db=db,
    )
    # The honest event alongside the notification above (P4R-12): the order
    # never completed, so no result is coming. Keyed on the order id.
    from src.services.order_failure_events import record_order_failed

    await record_order_failed(
        db,
        driver,
        screening_type="mvr",
        reason_code="ttl_expiry",
        provider="starpoint",
        order_ref=driver.mvr_order_id,
    )

    logger.warning(
        "starpoint_mvr_aged_out",
        driver_id=driver.id,
        client_id=driver.client_id,
        order_id=driver.mvr_order_id,
    )


async def _poll_starpoint_mvr_orders() -> None:
    if not _STARPOINT_MVR_IN_CORE:
        logger.info("starpoint_mvr_poll_skipped_core_pin_missing_provider")
        return

    from fleetmule_core.services.mvr_service.starpoint_provider import (
        build_starpoint_mvr_service,
    )
    from fleetmule_core.services.screening_account_service import ScreeningAccountError

    from src.services.starpoint_mvr_completion import complete_starpoint_mvr
    from src.settings import get_settings
    from src.workers.tasks._poll_datetimes import (
        is_starpoint_mvr_aged_out,
        starpoint_mvr_next_poll_at,
    )

    now = datetime.now(UTC)
    settings = get_settings()
    capsolver_api_key = settings.CAPSOLVER_API_KEY.get_secret_value().strip()

    redis_client = None
    if settings.REDIS_URL:
        from redis.asyncio import Redis as AsyncRedis

        redis_client = AsyncRedis.from_url(
            settings.REDIS_URL, socket_timeout=5, socket_connect_timeout=5
        )

    try:
        # One engine for the whole pass (``get_async_db_with_factory``); every
        # phase below opens its own short-lived session off ``session_factory``
        # rather than a fresh engine each time. ``NullPool`` means a session
        # that never runs a query never opens a real DB connection, so the
        # unused first session this yields costs nothing — and each session
        # below is opened, used, and closed well before the next one, so the
        # worker never holds one connection idle-in-transaction across a
        # carrier's — let alone the whole pass's — worth of portal I/O (a
        # browser login plus a per-driver status/PDF round trip, easily
        # minutes, which is long enough for Postgres or the network to drop
        # it — see permit_sync._release_db's docstring for the exact hazard).
        async with get_async_db_with_factory() as (_unused_session, session_factory):
            # Phase 1 — select + age-out, one short session. This is the only
            # part of the pass that reads/writes the pending-orders table.
            async with session_factory() as db:
                stmt = select(Driver).where(
                    Driver.mvr_provider == "starpoint",
                    Driver.mvr_status == "pending",
                    Driver.mvr_order_id.is_not(None),
                    Driver.mvr_completed_at.is_(None),
                )
                result = await db.exec(stmt)
                pending = list(result.all())

                if not pending:
                    logger.info("starpoint_mvr_poll_no_pending_drivers")
                    return

                # Age out first — no portal call, so it never counts against
                # the per-pass polling caps below.
                due: list[Driver] = []
                for driver in pending:
                    if driver.mvr_ordered_at is None:
                        logger.warning(
                            "starpoint_mvr_poll_missing_ordered_at",
                            driver_id=driver.id,
                        )
                        continue
                    if is_starpoint_mvr_aged_out(driver.mvr_ordered_at, now):
                        try:
                            await _age_out_starpoint_mvr(db, driver)
                        except Exception:
                            logger.error(
                                "starpoint_mvr_age_out_failed",
                                driver_id=driver.id,
                                exc_info=True,
                            )
                        continue
                    due.append(driver)

                if not due:
                    logger.info("starpoint_mvr_poll_nothing_due")
                    return

                # Which of the non-aged-out orders are due *this* pass, per
                # the tiered backoff. last_polled_at lives in Redis (Driver
                # carries no such column) keyed per driver, so the hourly
                # tier does not re-poll the same order on all six ten-minute
                # passes of an hour.
                candidates: list[tuple[Driver, datetime | None]] = []
                for driver in due:
                    last_polled_at = await _get_last_polled_at(redis_client, driver.id)
                    next_at = starpoint_mvr_next_poll_at(
                        ordered_at=driver.mvr_ordered_at,
                        last_polled_at=last_polled_at,
                        now=now,
                    )
                    if now >= next_at:
                        candidates.append((driver, last_polled_at))

                if not candidates:
                    logger.info("starpoint_mvr_poll_nothing_due_this_tier")
                    return

                # Oldest-first (never-polled sorts first) so a pass that
                # stops at its cap does not leave the same carriers behind
                # every time.
                epoch = datetime.min.replace(tzinfo=UTC)
                candidates.sort(key=lambda pair: pair[1] or epoch)

                by_carrier: dict[int, list[Driver]] = {}
                carrier_order: list[int] = []
                for driver, _ in candidates:
                    if driver.client_id not in by_carrier:
                        by_carrier[driver.client_id] = []
                        carrier_order.append(driver.client_id)
                    by_carrier[driver.client_id].append(driver)

                capped_carriers = carrier_order[:MAX_CARRIERS_PER_PASS]
                left_out_carriers = carrier_order[MAX_CARRIERS_PER_PASS:]
                if left_out_carriers:
                    logger.info(
                        "starpoint_mvr_poll_carrier_cap_reached",
                        carriers_left_out=len(left_out_carriers),
                    )

            # Phase 2 — portal work, outside the phase-1 session entirely.
            # The `Driver` rows loaded above stay usable
            # (expire_on_commit=False) since they only need attribute reads
            # from here; each write below gets its own fresh short-lived
            # session (same engine, via session_factory) rather than reusing
            # one connection across a whole carrier's — let alone the whole
            # pass's — worth of portal calls.
            polled_count = 0
            for client_id in capped_carriers:
                if polled_count >= MAX_ORDERS_PER_PASS:
                    logger.info(
                        "starpoint_mvr_poll_order_cap_reached",
                        orders_polled=polled_count,
                    )
                    break

                drivers = by_carrier[client_id]

                # One StarpointMVRService (one session) per carrier per pass —
                # the cookie cache makes every driver after the first in this
                # carrier's group effectively free, and is the whole
                # difference between polite and rate-limited. Resolving the
                # account is the only DB work it needs, so it gets its own
                # short session.
                try:
                    async with session_factory() as account_db:
                        service = await build_starpoint_mvr_service(
                            account_db,
                            client_id,
                            redis=redis_client,
                            capsolver_api_key=capsolver_api_key,
                        )
                except ScreeningAccountError as exc:
                    # Missing, disabled or undecryptable — not an error that
                    # should fail the pass. Orders are left pending.
                    logger.info(
                        "starpoint_mvr_poll_carrier_skipped_no_account",
                        client_id=client_id,
                        reason=exc.message,
                    )
                    continue

                for driver in drivers:
                    if polled_count >= MAX_ORDERS_PER_PASS:
                        break
                    try:
                        status_row = await service.get_order_status(driver.mvr_order_id)
                        # Fresh short session for the completion write itself
                        # — portal I/O already happened above, so this
                        # session's connection is only ever held for the
                        # write.
                        async with session_factory() as write_db:
                            await complete_starpoint_mvr(
                                write_db,
                                driver,
                                status_row=status_row,
                                service=service,
                            )
                    except Exception:
                        logger.error(
                            "starpoint_mvr_poll_driver_failed",
                            driver_id=driver.id,
                            client_id=client_id,
                            exc_info=True,
                        )
                    finally:
                        await _set_last_polled_at(redis_client, driver.id, now)
                        polled_count += 1

        logger.info(
            "starpoint_mvr_poll_summary",
            polled=polled_count,
            carriers=len(capped_carriers),
            carriers_left_out=len(left_out_carriers),
        )
    finally:
        if redis_client is not None:
            await redis_client.aclose()
