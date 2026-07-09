"""
Celery task: run a Clearinghouse browser check via Playwright.

Dispatched by the API endpoint, runs on the dedicated clearinghouse worker
(--queues=clearinghouse). Handles the full Playwright lifecycle including
login, 2FA, query wizard, and result capture.
"""

from __future__ import annotations

import re

import structlog

from src.workers.async_bridge import run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.clearinghouse_browser.run_clearinghouse_check",
    bind=True,
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    soft_time_limit=540,
    time_limit=600,
    queue="clearinghouse",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_clearinghouse_check(
    self,
    driver_id: int,
    query_type: str = "full",
    user_id: str | None = None,
    employer_usdot: str | None = None,
) -> dict | None:
    """Run a Clearinghouse browser check for a driver.

    Returns a dict with the result summary. The driver record is updated
    in-place by the async handler. Returns None only on the Celery retry
    path where self.retry() raises internally — callers never observe None.
    """
    from fleetmule_core.integrations.clearinghouse import (
        ClearinghouseSecurityCheckError,
    )

    try:
        return run_async(_run_check(driver_id, query_type, user_id, employer_usdot))
    except ClearinghouseSecurityCheckError as exc:
        # Login.gov no longer recognises the device — NON-retryable. Retrying
        # would only burn attempts against the same block (and could re-submit a
        # real FMCSA query). Flag distinctly for the operator and mark the
        # driver as error so it isn't left stuck on "dispatched".
        logger.error(
            "clearinghouse_security_check_failed",
            driver_id=driver_id,
            query_type=query_type,
            error=str(exc),
            non_retryable=True,
        )
        run_async(_mark_driver_error(driver_id, query_type, str(exc)))
        return {
            "success": False,
            "error": str(exc),
            "security_check_failed": True,
        }
    except Exception as exc:
        logger.error(
            "clearinghouse_browser_check_failed",
            driver_id=driver_id,
            query_type=query_type,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            # Permanent failure — mark driver as error so it's not stuck as "dispatched"
            run_async(_mark_driver_error(driver_id, query_type, str(exc)))
            raise


async def _run_check(
    driver_id: int,
    query_type: str,
    user_id: str | None,
    employer_usdot: str | None = None,
) -> dict:
    from datetime import UTC, datetime

    from fleetmule_core.integrations.clearinghouse import (
        DriverInfo,
        get_clearinghouse_check,
    )
    from fleetmule_core.integrations.clearinghouse.screenshot import (
        upload_clearinghouse_screenshot,
    )
    from fleetmule_core.models.candidate import CandidateActivity
    from fleetmule_core.models.driver import (
        ClearinghouseQueryType,
        ClearinghouseResult,
        ClearinghouseStatus,
        ClearinghouseSubmissionStatus,
        Driver,
    )

    from src.workers.async_bridge import get_async_db

    async with get_async_db() as db:
        driver = await Driver.find(db, driver_id)
        if not driver:
            return {"success": False, "error": f"Driver {driver_id} not found"}

        service = get_clearinghouse_check()
        if not service.is_configured():
            return {"success": False, "error": "Clearinghouse check not configured"}

        if not driver.license_number or not driver.license_state:
            return {"success": False, "error": "Missing license number/state"}
        if not driver.date_of_birth:
            return {"success": False, "error": "Missing date of birth"}

        qt = ClearinghouseQueryType(query_type)

        # Normalize CDL fields before sending to FMCSA:
        # - Strip non-alphanumeric chars from CDL number (hyphens, spaces, dots, etc.)
        # - Trim whitespace from name and state fields
        cdl_normalized = re.sub(r"[^A-Za-z0-9]", "", driver.license_number)

        driver_info = DriverInfo(
            first_name=(driver.first_name or "").strip(),
            last_name=(driver.last_name or "").strip(),
            dob_month=str(driver.date_of_birth.month),
            dob_day=str(driver.date_of_birth.day),
            dob_year=str(driver.date_of_birth.year),
            cdl_number=cdl_normalized,
            country="United States",
            state=(driver.license_state or "").strip(),
        )

        async def _should_cancel() -> bool:
            """Cooperative cancel signal.

            The clearinghouse worker runs ``--pool=solo`` so Celery's
            ``revoke(terminate=True)`` cannot interrupt a running task. The
            cancel endpoint instead resets the driver's submission status off
            ``dispatched``; a fresh read that no longer sees ``dispatched``
            means the user cancelled, so the browser flow should abort.
            """
            async with get_async_db() as cancel_db:
                current = await Driver.find(cancel_db, driver_id)
                if current is None:
                    return True
                if qt == ClearinghouseQueryType.limited:
                    return (
                        current.clearinghouse_limited_submission_status
                        != ClearinghouseSubmissionStatus.dispatched
                    )
                return (
                    current.clearinghouse_submission_status
                    != ClearinghouseSubmissionStatus.dispatched
                )

        result = await service.run_check(
            driver_info,
            query_type=qt,
            employer_usdot=employer_usdot,
            should_cancel=_should_cancel,
        )

        now = datetime.now(UTC)

        if getattr(result, "cancelled", False):
            # User cancelled mid-run. The cancel endpoint already reset the
            # driver's status to a clean slate and logged the activity, so leave
            # the record untouched and just stop.
            logger.info(
                "clearinghouse_check_cancelled_by_user",
                driver_id=driver_id,
                query_type=query_type,
            )
            return {"success": False, "cancelled": True, "message": result.message}

        if not result.success:
            error_msg = result.error or "Clearinghouse check failed."
            logger.error(
                "clearinghouse_driver_data_mismatch",
                driver_id=driver_id,
                error=error_msg,
                non_retryable=True,
            )
            driver.clearinghouse_queried_at = now
            if qt == ClearinghouseQueryType.limited:
                driver.clearinghouse_limited_submission_status = (
                    ClearinghouseSubmissionStatus.error
                )
                driver.clearinghouse_limited_status = ClearinghouseStatus.error
            else:
                driver.clearinghouse_submission_status = (
                    ClearinghouseSubmissionStatus.error
                )
                driver.clearinghouse_status = ClearinghouseStatus.error
            driver.clearinghouse_error_message = error_msg[:500] if error_msg else None
            await driver.save(db)

            activity = CandidateActivity(
                driver_id=driver.id,
                type="clearinghouse_query_failed",
                description=(
                    f"FMCSA Clearinghouse {query_type} check failed: {error_msg}"
                ),
                metadata_={
                    "query_type": query_type,
                    "method": "clearinghouse_check",
                    "error": error_msg,
                },
                actor_id=user_id,
            )
            await activity.save(db)

            if qt == ClearinghouseQueryType.limited:
                await _refund_limited_ch_if_charged(db, driver)

            return {"success": False, "error": error_msg}

        _result_to_status = {
            ClearinghouseResult.not_prohibited.value: ClearinghouseStatus.not_prohibited,
            ClearinghouseResult.prohibited.value: ClearinghouseStatus.prohibited,
            ClearinghouseResult.not_found.value: ClearinghouseStatus.not_found,
        }
        summary_status = _result_to_status.get(
            result.result or "",
            ClearinghouseStatus(result.submission_status),
        )

        driver.clearinghouse_error_message = None
        if qt == ClearinghouseQueryType.limited:
            driver.clearinghouse_limited_submission_status = result.submission_status
            driver.clearinghouse_limited_result = result.result
            driver.clearinghouse_limited_completed_at = (
                now
                if result.submission_status
                == ClearinghouseSubmissionStatus.completed.value
                else None
            )
            if result.query_id:
                driver.clearinghouse_limited_query_id = result.query_id
            driver.clearinghouse_limited_status = summary_status
        else:
            driver.clearinghouse_submission_status = result.submission_status
            driver.clearinghouse_result = result.result
            driver.clearinghouse_query_type = qt
            driver.clearinghouse_requested_at = now
            driver.clearinghouse_completed_at = (
                now
                if result.submission_status
                == ClearinghouseSubmissionStatus.completed.value
                else None
            )
            if result.query_id:
                driver.clearinghouse_query_id = result.query_id
            driver.clearinghouse_status = summary_status

        driver.clearinghouse_queried_at = now
        await driver.save(db)

        # Upload screenshot if available
        if result.screenshot_bytes:
            try:
                doc_type = (
                    "clearinghouse_full_query"
                    if qt == ClearinghouseQueryType.full
                    else "clearinghouse_limited_query"
                )
                s3_key = await upload_clearinghouse_screenshot(
                    db=db,
                    driver=driver,
                    screenshot_bytes=result.screenshot_bytes,
                    uploaded_by_id=user_id,
                    document_type=doc_type,
                )
                if qt == ClearinghouseQueryType.full:
                    driver.clearinghouse_screenshot_s3_key = s3_key
                else:
                    driver.clearinghouse_limited_screenshot_s3_key = s3_key
                await driver.save(db)
            except Exception as exc:
                logger.warning(
                    "clearinghouse_screenshot_upload_failed",
                    driver_id=driver.id,
                    error=str(exc),
                )

        # Upload PDF of detail page if available (completed queries only)
        if result.pdf_bytes:
            try:
                from fleetmule_core.integrations.clearinghouse.screenshot import (
                    upload_clearinghouse_pdf,
                )

                await upload_clearinghouse_pdf(
                    db=db,
                    driver=driver,
                    pdf_bytes=result.pdf_bytes,
                    uploaded_by_id=user_id,
                )
            except Exception as exc:
                logger.warning(
                    "clearinghouse_pdf_upload_failed",
                    driver_id=driver.id,
                    error=str(exc),
                )

        # Log activity
        activity = CandidateActivity(
            driver_id=driver.id,
            type="clearinghouse_queried",
            description=(f"FMCSA Clearinghouse {query_type} check completed"),
            metadata_={
                "query_type": query_type,
                "method": "clearinghouse_check",
                "submission_status": result.submission_status,
                "result": result.result,
            },
            actor_id=user_id,
        )
        await activity.save(db)

        # Auto-advance stage after clearinghouse result
        if result.submission_status == "completed":
            try:
                from fleetmule_core.services import hiring_service

                await hiring_service.maybe_auto_advance(
                    db,
                    candidate=driver,
                    trigger_step="clearinghouse",
                )
            except Exception:
                logger.warning(
                    "auto_advance_failed_after_clearinghouse",
                    driver_id=driver.id,
                    exc_info=True,
                )

        return {
            "success": result.success,
            "message": result.message,
            "submission_status": result.submission_status,
            "result": result.result,
            "query_id": result.query_id,
        }


@app.task(
    name="src.workers.tasks.clearinghouse_browser.cancel_clearinghouse_query",
    bind=True,
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    soft_time_limit=300,
    time_limit=360,
    queue="clearinghouse",
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def cancel_clearinghouse_query(
    self,
    driver_id: int,
    query_type: str,
    query_id: str,
    user_id: str | None = None,
) -> dict | None:
    """Cancel a submitted query directly on the FMCSA Clearinghouse portal.

    Best-effort: the driver record is already reset to a clean slate by the
    cancel endpoint before this runs. This task only unwinds the query at FMCSA
    so it no longer counts against the employer or awaits driver consent.
    """
    from fleetmule_core.integrations.clearinghouse import (
        ClearinghouseSecurityCheckError,
    )

    try:
        return run_async(_cancel_query(driver_id, query_type, query_id, user_id))
    except ClearinghouseSecurityCheckError as exc:
        # Device trust lost — NON-retryable. The portal cancel is best-effort;
        # retrying would just fail the same way until the bootstrap is re-run.
        logger.error(
            "clearinghouse_security_check_failed",
            driver_id=driver_id,
            query_type=query_type,
            query_id=query_id,
            error=str(exc),
            non_retryable=True,
        )
        return {
            "success": False,
            "error": str(exc),
            "query_id": query_id,
            "security_check_failed": True,
        }
    except Exception as exc:
        logger.error(
            "clearinghouse_query_cancel_failed",
            driver_id=driver_id,
            query_type=query_type,
            query_id=query_id,
            error=str(exc),
            exc_info=True,
        )
        self.retry(exc=exc)


async def _cancel_query(
    driver_id: int,
    query_type: str,
    query_id: str,
    user_id: str | None,
) -> dict:
    from fleetmule_core.integrations.clearinghouse import get_clearinghouse_check
    from fleetmule_core.models.candidate import CandidateActivity
    from fleetmule_core.models.driver import (
        ClearinghouseQueryType,
        ClearinghouseStatus,
        ClearinghouseSubmissionStatus,
        Driver,
    )
    from fleetmule_core.services.hiring_service import (
        reset_clearinghouse_query_state,
    )

    from src.workers.async_bridge import get_async_db

    service = get_clearinghouse_check()
    if not service.is_configured():
        return {"success": False, "error": "Clearinghouse check not configured"}

    result = await service.cancel_query(query_id)
    qt = ClearinghouseQueryType(query_type)

    async with get_async_db() as db:
        driver = await Driver.find(db, driver_id)
        if driver is not None:
            if result.success:
                # "Cancel Query" was submitted on the portal (or the query was
                # already gone) — now clear the local state to a clean slate so
                # the run buttons reappear.
                reset_clearinghouse_query_state(driver, qt)
                driver.clearinghouse_celery_task_id = None
                driver.clearinghouse_error_message = None
            else:
                # Portal cancel failed — the query is still pending at FMCSA.
                # Restore the prior in-flight state so it shows as pending (with
                # a Cancel button to retry) instead of being stuck on cancelling.
                if qt == ClearinghouseQueryType.full:
                    driver.clearinghouse_submission_status = (
                        ClearinghouseSubmissionStatus.consent_requested
                    )
                    driver.clearinghouse_status = ClearinghouseStatus.consent_requested
                else:
                    driver.clearinghouse_limited_submission_status = (
                        ClearinghouseSubmissionStatus.limited_query_submitted
                    )
                    driver.clearinghouse_limited_status = (
                        ClearinghouseStatus.limited_query_submitted
                    )
                driver.clearinghouse_error_message = (
                    "Failed to cancel the query on the FMCSA Clearinghouse portal."
                )
            await driver.save(db)

            activity = CandidateActivity(
                driver_id=driver.id,
                type="clearinghouse_query_cancelled",
                description=(
                    f"FMCSA Clearinghouse {query_type} query cancelled on the portal"
                    if result.success
                    else f"Failed to cancel FMCSA Clearinghouse {query_type} query "
                    "on the portal"
                ),
                metadata_={
                    "query_type": query_type,
                    "query_id": query_id,
                    "method": "clearinghouse_cancel_query",
                    "success": result.success,
                    "already_gone": result.already_gone,
                    "error": result.error,
                },
                actor_id=user_id,
            )
            await activity.save(db)

    return {
        "success": result.success,
        "message": result.message,
        "query_id": query_id,
        "already_gone": result.already_gone,
    }


async def _mark_driver_error(driver_id: int, query_type: str, error_msg: str) -> None:
    """Mark driver clearinghouse status as error after permanent task failure."""
    from fleetmule_core.models.driver import (
        ClearinghouseQueryType,
        ClearinghouseStatus,
        ClearinghouseSubmissionStatus,
        Driver,
    )

    from src.workers.async_bridge import get_async_db

    async with get_async_db() as db:
        driver = await Driver.find(db, driver_id)
        if not driver:
            return

        qt = ClearinghouseQueryType(query_type)
        if qt == ClearinghouseQueryType.limited:
            driver.clearinghouse_limited_submission_status = (
                ClearinghouseSubmissionStatus.error
            )
            driver.clearinghouse_limited_status = ClearinghouseStatus.error
        else:
            driver.clearinghouse_submission_status = ClearinghouseSubmissionStatus.error
            driver.clearinghouse_status = ClearinghouseStatus.error
        driver.clearinghouse_error_message = error_msg[:500] if error_msg else None
        await driver.save(db)
        logger.warning(
            "clearinghouse_check_marked_error",
            driver_id=driver_id,
            query_type=query_type,
            error=error_msg,
        )
        if qt == ClearinghouseQueryType.limited:
            await _refund_limited_ch_if_charged(db, driver)


async def _refund_limited_ch_if_charged(db, driver) -> None:
    """Idempotently credit back a charged limited Clearinghouse query that failed.

    Only limited queries are billed, and the debit's ledger reference is the
    driver's stored celery task id.  ``refund_screening`` no-ops when the query
    was never charged (full queries, price 0, no owner) or was already refunded,
    so this is safe to call from every terminal-error path and on re-runs.
    """
    reference = driver.clearinghouse_celery_task_id
    if not reference:
        return

    from fleetmule_core.models.billing import LedgerEntryType
    from fleetmule_core.services.billing import balance_service

    try:
        await balance_service.refund_screening(
            db,
            entry_type=LedgerEntryType.clearinghouse,
            reference=reference,
            description="Clearinghouse limited query failed — automatic refund",
        )
    except Exception:
        logger.warning(
            "clearinghouse_refund_failed", driver_id=driver.id, exc_info=True
        )
