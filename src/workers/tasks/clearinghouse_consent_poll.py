"""Celery task: poll pending Clearinghouse full-query consents via browser automation."""

from __future__ import annotations

import structlog
from fleetmule_core.models.driver import (
    ClearinghouseResult,
    ClearinghouseStatus,
    ClearinghouseSubmissionStatus,
    Driver,
)

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

LOCK_KEY = "clearinghouse:consent_poll:lock"
LOCK_TTL_SECONDS = 800  # ~13 min — must be > time_limit (600s) and < schedule (900s)

# A check still ``dispatched`` this long after it was queued never finished its
# browser run, so nothing will ever resolve it. Only that state is swept: a full
# query waiting on driver consent is open at FMCSA and is never given up on here
# (see ``CONSENT_WAITING_DAYS``).
STALE_THRESHOLD_DAYS = 7

STUCK_DISPATCH_MESSAGE = (
    "This Clearinghouse check stopped before it finished, so no result was "
    "recorded. It may still have filed a query at FMCSA: check the Clearinghouse "
    "portal for this driver before running it again."
)

# After this many days waiting on the driver, the query's timeline gets one
# "still waiting" entry. Nothing about the query changes: it stays
# consent_requested, keeps being polled, and the recruiter can cancel it.
CONSENT_WAITING_DAYS = 7
CONSENT_WAITING_ACTIVITY = "clearinghouse_consent_waiting"

# Each pending query costs a card lookup on the portal, and one that has dropped
# off the first page of /Query costs a detail-page visit. A cycle that checks too
# many runs past ``soft_time_limit`` and loses every result it had gathered, and
# the next cycle does the same. So each cycle checks at most this many, least
# recently checked first; the rest wait a cycle or two.
MAX_QUERIES_PER_CYCLE = 30
LAST_CHECKED_KEY = "clearinghouse:consent_poll:last_checked"

# Stored on the driver the first time an unrecognised card state is seen, and
# used to make the ERROR log (which drives the clearinghouse-consent-stuck
# CloudWatch alarm) fire ONCE per incident instead of on every ~8-minute cycle.
INDETERMINATE_NOTICE_TEMPLATE = (
    "The FMCSA Clearinghouse portal returned a query state we do not yet "
    "recognise, so the result could not be recorded automatically. "
    "Support has been notified. (Query {query_id}.)"
)


def indeterminate_notice(query_id: str) -> str:
    """Recruiter-visible notice for an unparseable card, keyed to its query.

    The query id is what makes the dedupe marker incident-scoped rather than
    driver-scoped. Nothing clears ``clearinghouse_error_message`` on re-dispatch
    (``hiring_service.dispatch_clearinghouse_check`` leaves it alone; only the
    cancel path clears it), so a driver flagged here whose query later ended by
    another route and who was then re-run would carry the old marker into the
    new query — and the next unparseable state would be deduped away without
    ever alarming. A re-dispatch mints a new query id, so the marker stops
    matching and the new incident escalates.
    """
    return INDETERMINATE_NOTICE_TEMPLATE.format(query_id=query_id)[:500]


# Terminal FMCSA outcomes that carry NO compliance result: the query ended
# without ever running. These MUST resolve the driver out of consent_requested —
# leaving them pending is what made driver 8941 retry 129 times over ~18h and
# re-fire the clearinghouse-consent-stuck alarm every cycle.
#
# Built at module scope on purpose: it is a constant, and a fleetmule-core pin
# that predates these enum members must fail loudly at import (blocking the
# deploy) instead of raising AttributeError inside the per-driver try, where the
# blanket ``except Exception`` would swallow it and fail EVERY resolved consent.
TERMINAL_NO_RESULT_MAP = {
    ClearinghouseResult.consent_refused.value: (
        ClearinghouseResult.consent_refused,
        ClearinghouseStatus.consent_refused,
        ClearinghouseSubmissionStatus.consent_refused,
        "clearinghouse_consent_refused",
        (
            "Driver refused consent on the FMCSA Clearinghouse portal — the "
            "query was closed without a result."
        ),
    ),
    ClearinghouseResult.cancelled.value: (
        ClearinghouseResult.cancelled,
        ClearinghouseStatus.cancelled,
        ClearinghouseSubmissionStatus.cancelled,
        "clearinghouse_query_cancelled_on_portal",
        (
            "The consent request was cancelled on the FMCSA Clearinghouse "
            "portal — the query was closed without a result."
        ),
    ),
}


@app.task(
    name="src.workers.tasks.clearinghouse_consent_poll.poll_clearinghouse_consents",
    soft_time_limit=540,
    time_limit=600,
    queue="clearinghouse",
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def poll_clearinghouse_consents():
    """Poll drivers awaiting Clearinghouse consent and update results when resolved.

    Uses a Redis distributed lock to prevent duplicate runs during rolling deploys.
    Runs on the dedicated clearinghouse worker (which has playwright/pyotp installed).
    """
    import redis

    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("clearinghouse_consent_poll_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL)
    if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("clearinghouse_consent_poll_skipped_locked")
        return

    try:
        run_async(_poll_clearinghouse_consents(redis_client=r))
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            logger.debug("redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True)


async def _poll_clearinghouse_consents(redis_client=None) -> None:
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.integrations.clearinghouse import (
        ClearinghouseSecurityCheckError,
        get_clearinghouse_check,
    )
    from fleetmule_core.integrations.clearinghouse.screenshot import (
        upload_clearinghouse_screenshot,
    )
    from fleetmule_core.models.candidate import CandidateActivity
    from sqlmodel import select
    # SMS temporarily disabled — uncomment when ready to enable
    # from fleetmule_core.integrations.sms import get_sms_service

    now = datetime.now(UTC)

    async with get_async_db() as db:
        # ------------------------------------------------------------------
        # 1. Find drivers awaiting consent resolution
        # ------------------------------------------------------------------
        # Drivers with a NULL query_id are deliberately included: a submit whose
        # tracking UUID could not be captured still has a live query at FMCSA,
        # and filtering those rows out (the old behaviour) made them invisible
        # to this poll forever. They are reconciled by driver identity below.
        stmt = select(Driver).where(
            Driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.consent_requested,
        )
        result = await db.exec(stmt)
        pending_drivers = list(result.all())

        if not pending_drivers:
            logger.info("clearinghouse_consent_poll_no_pending_drivers")
        else:
            total_pending = len(pending_drivers)
            pending_drivers = _select_cycle_batch(pending_drivers, redis_client, now)
            logger.info(
                "clearinghouse_consent_poll_started",
                count=len(pending_drivers),
                total_pending=total_pending,
            )

            # ------------------------------------------------------------------
            # 2. Verify service is configured (playwright/pyotp available)
            # ------------------------------------------------------------------
            service = get_clearinghouse_check()
            if not service.is_configured():
                logger.warning(
                    "clearinghouse_consent_poll_skipped_not_configured",
                    driver_count=len(pending_drivers),
                )
            else:
                # ------------------------------------------------------------------
                # 3a. Reconcile drivers submitted without a tracking UUID
                # ------------------------------------------------------------------
                untracked = [d for d in pending_drivers if not d.clearinghouse_query_id]
                if untracked:
                    try:
                        await _backfill_missing_query_ids(db, service, untracked)
                    except ClearinghouseSecurityCheckError as exc:
                        # Shared-login problem — see the handler below; skip the
                        # cycle rather than looping into the same block.
                        logger.error(
                            "clearinghouse_security_check_failed",
                            driver_count=len(untracked),
                            error=str(exc),
                            non_retryable=True,
                        )
                        return
                    except Exception as exc:
                        # Reconciliation is best-effort — a failure here must not
                        # stop the normal consent poll for tracked drivers.
                        logger.error(
                            "clearinghouse_query_id_backfill_failed",
                            driver_count=len(untracked),
                            error=str(exc),
                            exc_info=True,
                        )

                # ------------------------------------------------------------------
                # 3b. Run browser-based consent check for all pending query IDs
                # (including any just backfilled, so an already-completed query
                # resolves in this same cycle)
                # ------------------------------------------------------------------
                query_ids = [
                    d.clearinghouse_query_id
                    for d in pending_drivers
                    if d.clearinghouse_query_id
                ]
                # ``check_pending_queries`` short-circuits on an empty list, so
                # no browser session is launched when nothing is trackable.
                try:
                    pending_results = await service.check_pending_queries(query_ids)
                except ClearinghouseSecurityCheckError as exc:
                    # Login.gov no longer recognises the device — a shared-login
                    # problem, NOT a per-driver failure. Do NOT retry (autoretry
                    # would loop into the same block) and do NOT mark the pending
                    # drivers as error (their consent state is intact). Skip the
                    # rest of this cycle; a later cycle (after the storage_state
                    # bootstrap is re-run) resolves the drivers. Missing a cycle
                    # is harmless: nothing here gives up on a pending consent.
                    logger.error(
                        "clearinghouse_security_check_failed",
                        driver_count=len(pending_drivers),
                        error=str(exc),
                        non_retryable=True,
                    )
                    return

                # Build lookup dict for quick access
                results_by_id = {r.query_id: r for r in pending_results}

                resolved_count = 0
                still_pending_count = 0
                terminal_no_result_count = 0
                # Seen on the portal this cycle and still waiting on the driver.
                confirmed_waiting: list[Driver] = []
                # SMS temporarily disabled — uncomment when ready to enable
                # sms_service = get_sms_service()

                for driver in pending_drivers:
                    query_id = driver.clearinghouse_query_id
                    if not query_id:
                        # Reconciliation could not find this driver's query on
                        # the portal this cycle — keep it in consent_requested
                        # (the query still exists at FMCSA) and retry next time.
                        still_pending_count += 1
                        logger.warning(
                            "clearinghouse_consent_poll_query_id_still_missing",
                            driver_id=driver.id,
                        )
                        continue

                    pending_result = results_by_id.get(query_id)
                    if not pending_result or not pending_result.resolved:
                        still_pending_count += 1

                        if pending_result and not getattr(
                            pending_result, "indeterminate", False
                        ):
                            confirmed_waiting.append(driver)

                        # Indeterminate: the card was NOT in the still-pending
                        # "warning" state, yet no result text could be scraped.
                        # Persist the screenshot artifact and log distinctly so
                        # ops can inspect the real FMCSA markup. Deliberately do
                        # NOT write a compliance result — the driver stays in
                        # consent_requested for the next poll cycle.
                        if pending_result and getattr(
                            pending_result, "indeterminate", False
                        ):
                            # Only the FIRST sighting escalates. Re-alarming
                            # (and re-uploading the same screenshot) on every
                            # cycle is what turned one refused consent into 129
                            # alarm firings; a state we still cannot parse after
                            # the first cycle is the same single incident. The
                            # poll keeps checking it, and the recruiter can
                            # cancel it.
                            notice = indeterminate_notice(query_id)
                            already_flagged = (
                                driver.clearinghouse_error_message == notice
                            )

                            if already_flagged:
                                logger.warning(
                                    "clearinghouse_consent_poll_indeterminate_state_repeat",
                                    driver_id=driver.id,
                                    query_id=query_id,
                                )
                                continue

                            screenshot_s3_key = None
                            if pending_result.screenshot_bytes:
                                try:
                                    screenshot_s3_key = (
                                        await upload_clearinghouse_screenshot(
                                            db=db,
                                            driver=driver,
                                            screenshot_bytes=(
                                                pending_result.screenshot_bytes
                                            ),
                                            uploaded_by_id=None,
                                            document_type="clearinghouse_full_query",
                                        )
                                    )
                                except Exception as exc:
                                    logger.warning(
                                        "clearinghouse_consent_poll_indeterminate_screenshot_upload_failed",
                                        driver_id=driver.id,
                                        query_id=query_id,
                                        error=str(exc),
                                    )

                            try:
                                driver.clearinghouse_error_message = notice
                                await driver.save(db)
                            except Exception:
                                # Best-effort dedupe marker — never let it stop
                                # the escalation below.
                                logger.warning(
                                    "clearinghouse_consent_poll_indeterminate_flag_failed",
                                    driver_id=driver.id,
                                    exc_info=True,
                                )

                            logger.error(
                                "clearinghouse_consent_poll_indeterminate_state",
                                driver_id=driver.id,
                                query_id=query_id,
                                screenshot_s3_key=screenshot_s3_key,
                            )
                        continue

                    # ----------------------------------------------------------
                    # 4. Update driver record for resolved consents
                    # ----------------------------------------------------------
                    try:
                        result_str = pending_result.result

                        if result_str in TERMINAL_NO_RESULT_MAP:
                            (
                                ch_result,
                                ch_status,
                                ch_submission_status,
                                activity_type,
                                explanation,
                            ) = TERMINAL_NO_RESULT_MAP[result_str]

                            driver.clearinghouse_result = ch_result
                            driver.clearinghouse_status = ch_status
                            driver.clearinghouse_submission_status = (
                                ch_submission_status
                            )
                            driver.clearinghouse_completed_at = now
                            driver.clearinghouse_queried_at = now
                            # User-visible explanation of why the check stopped;
                            # the recruiter can re-run once it is addressed.
                            driver.clearinghouse_error_message = explanation[:500]
                            await driver.save(db)

                            if pending_result.screenshot_bytes:
                                try:
                                    s3_key = await upload_clearinghouse_screenshot(
                                        db=db,
                                        driver=driver,
                                        screenshot_bytes=(
                                            pending_result.screenshot_bytes
                                        ),
                                        uploaded_by_id=None,
                                        document_type="clearinghouse_full_query",
                                    )
                                    driver.clearinghouse_screenshot_s3_key = s3_key
                                    await driver.save(db)
                                except Exception as exc:
                                    logger.warning(
                                        "clearinghouse_consent_poll_screenshot_upload_failed",
                                        driver_id=driver.id,
                                        query_id=query_id,
                                        error=str(exc),
                                    )

                            activity = CandidateActivity(
                                driver_id=driver.id,
                                type=activity_type,
                                description=explanation,
                                metadata_={
                                    "result": result_str,
                                    "method": "consent_poll",
                                    "query_id": query_id,
                                },
                            )
                            await activity.save(db)

                            # Deliberately NOT done here, unlike a real result:
                            #  - no stage auto-advance (nothing was cleared)
                            #  - no AI screening review (there is no report)
                            # Logged at INFO: this is a normal, expected FMCSA
                            # outcome, not an operations failure, so it must not
                            # feed the consent-stuck alarm.
                            terminal_no_result_count += 1
                            # H-035: a refused / cancelled consent needs a
                            # human decision. Task + notice, once (keyed).
                            try:
                                from src.services.clearinghouse_result_followup import (
                                    handle_not_completed,
                                )

                                await handle_not_completed(
                                    db,
                                    driver=driver,
                                    query_type="full",
                                    reason=(
                                        "consent_refused"
                                        if result_str
                                        == ClearinghouseResult.consent_refused.value
                                        else "query_cancelled"
                                    ),
                                    detail=explanation,
                                )
                            except Exception:
                                await db.rollback()
                                logger.warning(
                                    "clearinghouse_consent_followup_failed",
                                    query_id=query_id,
                                    exc_info=True,
                                )
                            logger.info(
                                "clearinghouse_consent_terminal_no_result",
                                driver_id=driver.id,
                                query_id=query_id,
                                result=result_str,
                            )
                            continue

                        _result_map = {
                            ClearinghouseResult.not_prohibited.value: (
                                ClearinghouseResult.not_prohibited,
                                ClearinghouseStatus.not_prohibited,
                            ),
                            ClearinghouseResult.prohibited.value: (
                                ClearinghouseResult.prohibited,
                                ClearinghouseStatus.prohibited,
                            ),
                            ClearinghouseResult.not_found.value: (
                                ClearinghouseResult.not_found,
                                ClearinghouseStatus.not_found,
                            ),
                        }

                        if result_str is None or result_str not in _result_map:
                            # Consent resolved but result text couldn't be
                            # scraped — leave in consent_requested for the
                            # next poll cycle rather than recording a false
                            # result on a safety-critical compliance screen.
                            logger.error(
                                "clearinghouse_consent_poll_result_unparseable",
                                driver_id=driver.id,
                                query_id=query_id,
                                raw_result=result_str,
                            )
                            still_pending_count += 1
                            continue

                        ch_result, ch_status = _result_map[result_str]

                        driver.clearinghouse_result = ch_result
                        driver.clearinghouse_submission_status = (
                            ClearinghouseSubmissionStatus.completed
                        )
                        driver.clearinghouse_completed_at = now
                        driver.clearinghouse_status = ch_status
                        driver.clearinghouse_queried_at = now
                        # Clear any earlier "state we could not parse" notice —
                        # the query did resolve in the end.
                        driver.clearinghouse_error_message = None
                        await driver.save(db)

                        # Upload screenshot if available
                        if pending_result.screenshot_bytes:
                            try:
                                s3_key = await upload_clearinghouse_screenshot(
                                    db=db,
                                    driver=driver,
                                    screenshot_bytes=pending_result.screenshot_bytes,
                                    uploaded_by_id=None,
                                    document_type="clearinghouse_full_query",
                                )
                                driver.clearinghouse_screenshot_s3_key = s3_key
                                await driver.save(db)
                            except Exception as exc:
                                logger.warning(
                                    "clearinghouse_consent_poll_screenshot_upload_failed",
                                    driver_id=driver.id,
                                    query_id=query_id,
                                    error=str(exc),
                                )

                        # Upload PDF of detail page if available
                        if pending_result.pdf_bytes:
                            try:
                                from fleetmule_core.integrations.clearinghouse.screenshot import (
                                    upload_clearinghouse_pdf,
                                )

                                await upload_clearinghouse_pdf(
                                    db=db,
                                    driver=driver,
                                    pdf_bytes=pending_result.pdf_bytes,
                                    uploaded_by_id=None,
                                )
                            except Exception as exc:
                                logger.warning(
                                    "clearinghouse_consent_poll_pdf_upload_failed",
                                    driver_id=driver.id,
                                    query_id=query_id,
                                    error=str(exc),
                                )

                        # Audit trail
                        activity = CandidateActivity(
                            driver_id=driver.id,
                            type="clearinghouse_consent_resolved",
                            description=(
                                f"Clearinghouse consent accepted — result: {result_str}"
                            ),
                            metadata_={
                                "result": result_str,
                                "method": "consent_poll",
                                "query_id": query_id,
                            },
                        )
                        await activity.save(db)

                        # Auto-advance stage after clearinghouse consent resolved
                        try:
                            from fleetmule_core.services import hiring_service

                            await hiring_service.maybe_auto_advance(
                                db,
                                candidate=driver,
                                trigger_step="clearinghouse",
                            )
                        except Exception:
                            logger.warning(
                                "auto_advance_failed_after_clearinghouse_consent",
                                driver_id=driver.id,
                                exc_info=True,
                            )

                        # Review + notification. A prohibited result takes the
                        # urgent human-only path (P4R-25) instead of the
                        # ordinary review notice; same claim as the browser
                        # path, so a result seen by both is announced once.
                        await _follow_up_resolved(
                            db,
                            driver=driver,
                            result=result_str,
                            query_id=query_id,
                        )

                        # SMS temporarily disabled — uncomment when ready to enable
                        # if sms_service.is_configured() and driver.phone:
                        #     sms_type = None
                        #     if ch_result == ClearinghouseResult.prohibited:
                        #         sms_type = "clearinghouse_failed"
                        #     elif ch_result == ClearinghouseResult.not_prohibited:
                        #         sms_type = "clearinghouse_passed"
                        #
                        #     if sms_type:
                        #         try:
                        #             await sms_service.send_hiring_sms(
                        #                 driver,
                        #                 sms_type,
                        #                 {
                        #                     "candidateName": (
                        #                         f"{driver.first_name} {driver.last_name}"
                        #                     )
                        #                 },
                        #             )
                        #         except Exception as exc:
                        #             logger.warning(
                        #                 "clearinghouse_consent_poll_sms_failed",
                        #                 driver_id=driver.id,
                        #                 error=str(exc),
                        #             )

                        resolved_count += 1
                        logger.info(
                            "clearinghouse_consent_resolved",
                            driver_id=driver.id,
                            query_id=query_id,
                            result=result_str,
                        )

                    except Exception as exc:
                        logger.error(
                            "clearinghouse_consent_poll_driver_update_failed",
                            driver_id=driver.id,
                            query_id=query_id,
                            error=str(exc),
                            exc_info=True,
                        )

                waiting_noted = await _note_long_consent_waits(
                    db, confirmed_waiting, now
                )

                logger.info(
                    "clearinghouse_consent_poll_summary",
                    resolved=resolved_count,
                    terminal_no_result=terminal_no_result_count,
                    still_pending=still_pending_count,
                    long_waits_noted=waiting_noted,
                )

        # ------------------------------------------------------------------
        # 5. Stuck dispatches — a check that never finished its browser run
        # ------------------------------------------------------------------
        # consent_requested is deliberately NOT swept. That query is open at
        # FMCSA and only FMCSA closes it (a result, a refusal, a cancellation)
        # or the recruiter does, through cancel. Sweeping it to ``error`` (the
        # old behaviour) stopped the poll watching it, so a late consent was
        # lost; it could not be cancelled, and a re-run filed a second query.
        stale_threshold = now - timedelta(days=STALE_THRESHOLD_DAYS)
        stale_stmt = select(Driver).where(
            Driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.dispatched,
            Driver.clearinghouse_queried_at < stale_threshold,
            Driver.clearinghouse_queried_at.is_not(None),
        )
        stale_result = await db.exec(stale_stmt)
        stale_drivers = list(stale_result.all())

        if stale_drivers:
            logger.warning(
                "clearinghouse_consent_poll_expiring_stale_drivers",
                count=len(stale_drivers),
                threshold_days=STALE_THRESHOLD_DAYS,
            )

        for driver in stale_drivers:
            try:
                driver.clearinghouse_submission_status = (
                    ClearinghouseSubmissionStatus.error
                )
                driver.clearinghouse_status = ClearinghouseStatus.error
                driver.clearinghouse_error_message = STUCK_DISPATCH_MESSAGE
                await driver.save(db)

                activity = CandidateActivity(
                    driver_id=driver.id,
                    type="clearinghouse_expired",
                    description=STUCK_DISPATCH_MESSAGE,
                    metadata_={
                        "reason": "dispatch_never_finished",
                        "threshold_days": STALE_THRESHOLD_DAYS,
                        "query_id": driver.clearinghouse_query_id,
                        "previous_status": str(
                            ClearinghouseSubmissionStatus.dispatched
                        ),
                    },
                )
                await activity.save(db)

                stuck_days = _days_since(driver.clearinghouse_queried_at, now)

                # Distinct, alert-worthy event so ops can be paged: a browser
                # run that never finished is an operations failure. The
                # applicant/driver is NOT notified.
                logger.error(
                    "clearinghouse_consent_stale_expired",
                    driver_id=driver.id,
                    query_id=driver.clearinghouse_query_id,
                    stuck_days=stuck_days,
                    queried_at=str(driver.clearinghouse_queried_at),
                    threshold_days=STALE_THRESHOLD_DAYS,
                )

            except Exception as exc:
                logger.error(
                    "clearinghouse_consent_poll_expire_driver_failed",
                    driver_id=driver.id,
                    error=str(exc),
                    exc_info=True,
                )


def _days_since(moment, now) -> int | None:
    """Whole days from *moment* to *now*, or None when *moment* is not a datetime.

    Stored timestamps can come back naive from some drivers; they are UTC.
    """
    from datetime import UTC, datetime

    if not isinstance(moment, datetime):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (now - moment).days


def _select_cycle_batch(drivers: list, redis_client, now) -> list:
    """The pending drivers this cycle checks: at most ``MAX_QUERIES_PER_CYCLE``.

    Least recently checked first, from a Redis hash of driver id → when it was
    last picked, so a backlog rotates through every query rather than checking
    the same first page forever. Picked drivers are stamped before they are
    checked: a batch that fails still moves to the back of the line instead of
    starving the rest. Without Redis (or if it errors) the order falls back to
    driver id, which still caps the cycle.
    """
    if len(drivers) <= MAX_QUERIES_PER_CYCLE:
        return drivers

    last_checked: dict[int, float] = {}
    if redis_client is not None:
        try:
            raw = redis_client.hgetall(LAST_CHECKED_KEY) or {}
            last_checked = {int(k): float(v) for k, v in raw.items()}
        except Exception:
            logger.warning(
                "clearinghouse_consent_poll_rotation_read_failed", exc_info=True
            )

    ordered = sorted(drivers, key=lambda d: (last_checked.get(d.id, 0.0), d.id))
    batch = ordered[:MAX_QUERIES_PER_CYCLE]

    if redis_client is not None:
        try:
            stamp = now.timestamp()
            pending_ids = {d.id for d in drivers}
            gone = [str(i) for i in last_checked if i not in pending_ids]
            pipe = redis_client.pipeline()
            pipe.hset(LAST_CHECKED_KEY, mapping={str(d.id): stamp for d in batch})
            if gone:
                pipe.hdel(LAST_CHECKED_KEY, *gone)
            pipe.execute()
        except Exception:
            logger.warning(
                "clearinghouse_consent_poll_rotation_write_failed", exc_info=True
            )

    logger.info(
        "clearinghouse_consent_poll_batch_capped",
        total_pending=len(drivers),
        checked_this_cycle=len(batch),
    )
    return batch


async def _note_long_consent_waits(db, drivers: list, now) -> int:
    """Add one "still waiting" timeline entry per query waiting a week or more.

    Only for queries the portal showed as still pending this cycle. The entry
    is keyed to the query id, so a re-run after a cancel gets its own entry.
    This changes nothing about the query: it stays ``consent_requested`` and
    keeps being polled. Logged at INFO: a driver who has not consented yet is
    an ordinary hiring outcome, not an operations failure, so it must not feed
    an alarm. Best-effort: a failure here never fails the poll.
    """
    from fleetmule_core.models.candidate import CandidateActivity
    from sqlmodel import select

    due = []
    for driver in drivers:
        days = _days_since(
            driver.clearinghouse_requested_at or driver.clearinghouse_queried_at,
            now,
        )
        if days is not None and days >= CONSENT_WAITING_DAYS:
            due.append((driver, days))
    if not due:
        return 0

    try:
        existing = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id.in_([d.id for d, _ in due]),
                CandidateActivity.type == CONSENT_WAITING_ACTIVITY,
            )
        )
        already = {
            (a.driver_id, (a.metadata_ or {}).get("query_id")) for a in existing.all()
        }
    except Exception:
        logger.warning("clearinghouse_consent_waiting_lookup_failed", exc_info=True)
        return 0

    noted = 0
    for driver, days in due:
        query_id = driver.clearinghouse_query_id
        if (driver.id, query_id) in already:
            continue
        try:
            activity = CandidateActivity(
                driver_id=driver.id,
                type=CONSENT_WAITING_ACTIVITY,
                description=(
                    f"Still waiting on the driver's Clearinghouse consent after "
                    f"{days} days. We keep checking FMCSA automatically. Ask the "
                    "driver to approve the request on the Clearinghouse portal, "
                    "or cancel the query."
                ),
                metadata_={
                    "query_id": query_id,
                    "days_waiting": days,
                    "method": "consent_poll",
                },
            )
            await activity.save(db)
            noted += 1
            logger.info(
                "clearinghouse_consent_waiting_long",
                driver_id=driver.id,
                query_id=query_id,
                days_waiting=days,
            )
        except Exception:
            logger.warning(
                "clearinghouse_consent_waiting_note_failed",
                driver_id=driver.id,
                exc_info=True,
            )
    return noted


async def _follow_up_resolved(db, *, driver, result: str, query_id: str) -> None:
    """Best-effort follow-up for a resolved full query; never fails the poll."""
    driver_id = driver.id  # read before any rollback expires the row
    try:
        from src.services import clearinghouse_result_followup as followup
        from src.settings.settings import get_settings

        await followup.run_completed_followup(
            db,
            driver=driver,
            query_type="full",
            result=result,
            query_ref=str(query_id),
            redis_url=get_settings().REDIS_URL,
        )
    except Exception:
        await db.rollback()
        logger.warning(
            "clearinghouse_consent_result_followup_failed",
            driver_id=driver_id,
            query_id=query_id,
            exc_info=True,
        )


async def _backfill_missing_query_ids(db, service, drivers: list) -> int:
    """Find and persist the FMCSA query UUID for drivers submitted without one.

    A full query whose tracking UUID was never captured still exists at FMCSA.
    Locate it on the portal by driver identity (name + CDL) using the shared
    core lookup, then write the UUID back so the very next steps — and every
    later cycle — track the query normally. Returns the number backfilled.
    """
    from fleetmule_core.integrations.clearinghouse import DriverQueryLookup
    from fleetmule_core.models.candidate import CandidateActivity

    lookups = [
        DriverQueryLookup(
            key=str(driver.id),
            first_name=(driver.first_name or "").strip(),
            last_name=(driver.last_name or "").strip(),
            cdl_number=(driver.license_number or "").strip(),
        )
        for driver in drivers
    ]

    logger.info(
        "clearinghouse_query_id_backfill_started",
        driver_count=len(lookups),
    )

    found = await service.find_query_ids(lookups)

    backfilled = 0
    for driver in drivers:
        query_id = found.get(str(driver.id))
        if not query_id:
            continue

        driver.clearinghouse_query_id = query_id
        # The reconciled query is trackable again — clear the "we lost the
        # tracking ID" notice so the UI stops warning about it.
        driver.clearinghouse_error_message = None
        await driver.save(db)

        activity = CandidateActivity(
            driver_id=driver.id,
            type="clearinghouse_query_id_reconciled",
            description=(
                "Recovered the FMCSA Clearinghouse tracking ID for a query that "
                "was submitted without one"
            ),
            metadata_={
                "query_id": query_id,
                "method": "consent_poll_reconcile",
            },
        )
        await activity.save(db)

        backfilled += 1
        logger.info(
            "clearinghouse_query_id_backfilled",
            driver_id=driver.id,
            query_id=query_id,
        )

    logger.info(
        "clearinghouse_query_id_backfill_complete",
        driver_count=len(lookups),
        backfilled=backfilled,
    )
    return backfilled
