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

STALE_THRESHOLD_DAYS = 7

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
    cancel path clears it), so a driver flagged here, swept to error by the
    7-day sweep and then re-run by a recruiter would carry the old marker into
    the new query — and the next unparseable state would be deduped away
    without ever alarming. A re-dispatch mints a new query id, so the marker
    stops matching and the new incident escalates.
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
        run_async(_poll_clearinghouse_consents())
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            logger.debug("redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True)


async def _poll_clearinghouse_consents() -> None:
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
            logger.info(
                "clearinghouse_consent_poll_started",
                count=len(pending_drivers),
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
                    # bootstrap is re-run) resolves the drivers and runs the
                    # stale-TTL sweep. Missing one ~15-min sweep is harmless
                    # given the 7-day stale threshold.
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
                            # the first cycle is the same single incident, and
                            # the 7-day stale sweep below is its backstop.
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

                        # Enqueue AI review + notification
                        from src.workers.tasks.screening_ai_review import (
                            run_screening_ai_review,
                        )

                        run_screening_ai_review.delay(
                            driver_id=driver.id,
                            screening_type="clearinghouse",
                            send_notification=True,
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

                logger.info(
                    "clearinghouse_consent_poll_summary",
                    resolved=resolved_count,
                    terminal_no_result=terminal_no_result_count,
                    still_pending=still_pending_count,
                )

        # ------------------------------------------------------------------
        # 5. TTL expiry — mark stale drivers as error
        # ------------------------------------------------------------------
        stale_threshold = now - timedelta(days=STALE_THRESHOLD_DAYS)
        stale_stmt = select(Driver).where(
            Driver.clearinghouse_submission_status.in_(
                [
                    ClearinghouseSubmissionStatus.dispatched,
                    ClearinghouseSubmissionStatus.consent_requested,
                ]
            ),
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
                previous_status = driver.clearinghouse_submission_status

                driver.clearinghouse_submission_status = (
                    ClearinghouseSubmissionStatus.error
                )
                driver.clearinghouse_status = ClearinghouseStatus.error
                await driver.save(db)

                activity = CandidateActivity(
                    driver_id=driver.id,
                    type="clearinghouse_expired",
                    description=(
                        f"Clearinghouse query expired after {STALE_THRESHOLD_DAYS} days "
                        f"without resolution. Previous status: "
                        f"{previous_status}"
                    ),
                    metadata_={
                        "reason": "ttl_expiry",
                        "threshold_days": STALE_THRESHOLD_DAYS,
                        "query_id": driver.clearinghouse_query_id,
                        "previous_status": str(previous_status),
                    },
                )
                await activity.save(db)

                # How long the query sat unresolved before expiry.
                queried_at = driver.clearinghouse_queried_at
                stuck_days: int | None = None
                if queried_at is not None:
                    try:
                        ref = queried_at
                        if ref.tzinfo is None:
                            ref = ref.replace(tzinfo=UTC)
                        stuck_days = (now - ref).days
                    except Exception:
                        stuck_days = None

                logger.warning(
                    "clearinghouse_driver_expired",
                    driver_id=driver.id,
                    queried_at=str(driver.clearinghouse_queried_at),
                )

                # Distinct, alert-worthy event so ops can be paged (pairs with
                # the CloudWatch login-blocked alarm pattern). Applicant/driver
                # is NOT notified — this is an operations signal only.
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
