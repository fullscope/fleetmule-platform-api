"""Shared StarPoint MVR completion handler (ticket 5, Part C).

StarPoint has no webhook — the polling task
(``src/workers/tasks/starpoint_mvr_poll.py``) *is* the completion path, and
``refresh_mvr_status`` (a user-initiated poll) can race it. Both call
:func:`complete_starpoint_mvr`, which must therefore be **idempotent**: the
poller is at-least-once, so running this twice for the same order must
attach one document, fire one AI review, and never move
``mvr_completed_at``.

Mirrors ``webhooks.py::_process_tazworks_order_completed`` step for step,
with two deliberate differences:

- **No refund path.** TazWorks is a Fleetmule prepaid debit, refunded on
  ``error``/``cancelled`` because the carrier paid Fleetmule for nothing.
  StarPoint is vendor-billed — the carrier's own card is charged by StarPoint
  at order time — so Fleetmule never held money to give back. Do not add a
  ``balance_service`` call here; there is nothing for it to refund.
- **No durable report URL.** ``driver.mvr_report_url`` is always left
  ``None``. StarPoint's report viewer is reached through an ``MVRDR`` handle
  that is *session-scoped* — the portal abandons the session on an unknown
  handle (recon §5.4) — so persisting one would produce a link that logs the
  next person to click it out of their own StarPoint session.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.constants.required_documents import MVR_REPORT_DOC_TYPE
from fleetmule_core.integrations.starpoint.failures import StarpointOperationError
from fleetmule_core.integrations.starpoint.parse import MvrReport, parse_mvr_pdf
from fleetmule_core.models.driver import Driver
from fleetmule_core.services import hiring_service
from fleetmule_core.services.mvr_service.starpoint_provider import derive_mvr_verdict
from fleetmule_core.services.screening_report_service import attach_screening_report
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger(__name__)


async def complete_starpoint_mvr(
    db: AsyncSession,
    driver: Driver,
    *,
    status_row: dict[str, Any],
    service: Any,
) -> None:
    """Apply a StarPoint order status to *driver*, completing it if ready.

    Args:
        status_row: ``StarpointMVRService.get_order_status``'s return —
            ``{"status": "complete" | "pending" | "not_found", ...}``.
        service: The already-built, carrier-scoped ``StarpointMVRService``
            the caller used to fetch *status_row*, reused here for the PDF
            fetch so the poller's one-session-per-carrier is not doubled by
            a second build.
    """
    # 1. Duplicate guard. Idempotent against redelivery (the poller) or a
    # race with a manual refresh. There is no event timestamp to compare —
    # StarPoint has no webhook — so "already completed AND already attached"
    # is the whole guard: a "report_ready" order (Complete per the portal,
    # but the PDF was unfetchable/unparseable at the time) is completed with
    # no document attached, and must stay retryable by a later
    # refresh-mvr/poller pass rather than becoming a dead end that only
    # backfill-mvr-pdf can recover — see the "report_ready" branch below.
    if driver.mvr_completed_at is not None and driver.mvr_report_document_id:
        logger.info(
            "starpoint_mvr_completion_already_completed",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
        )
        return

    status = (status_row or {}).get("status")

    # 2. "Complete" is the only ready state. A "not_found" status (a
    # transient Search.aspx lookup miss) is left exactly like "pending" —
    # the order still exists at the portal under our own Reference, and the
    # next pass retries.
    if status != "complete":
        logger.debug(
            "starpoint_mvr_completion_not_ready",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
            status=status,
        )
        return

    # 3. PDF. Fetched once (best-effort — StarpointMVRService.get_order_report_pdf
    # never raises). A fetch failure is non-fatal: readiness came from the
    # status row above, not the PDF.
    pdf_bytes = await service.get_order_report_pdf(driver.mvr_order_id)

    if pdf_bytes is None:
        # Complete per Search.aspx but the PDF could not be fetched this
        # pass (session hiccup, handle resolution, transient portal error).
        # Leave the driver "pending" so the poller's own SELECT retries it —
        # a "report_ready" with no document would read as a finished step
        # to candidate readiness while nothing is on file. The poller's
        # 5-business-day age-out is the backstop if it never becomes
        # fetchable.
        logger.warning(
            "starpoint_mvr_completion_pdf_unavailable_will_retry",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
        )
        return

    # 4. Verdict — parsed BEFORE anything is attached or written. A "Complete"
    # status row can still return the "STATE IS DOWN / DO NOT RE-ORDER"
    # placeholder (a race between Search.aspx flipping to Complete and the
    # report generator catching up), and that placeholder must never be filed
    # as the driver's MVR report — attaching first and checking the content
    # after is exactly how a placeholder PDF used to end up on file.
    report: MvrReport | None = None
    if pdf_bytes is not None:
        try:
            report = parse_mvr_pdf(pdf_bytes)
        except StarpointOperationError:
            logger.error(
                "starpoint_mvr_pdf_parse_failed",
                driver_id=driver.id,
                order_id=driver.mvr_order_id,
                exc_info=True,
            )
            report = None

    mvr_status, mvr_result = derive_mvr_verdict(report)

    # 4b. Identity. An adopted order was matched on the applicant's *name*
    # alone (the search grid carries nothing else), so a common name can
    # resolve to somebody else's report. The report header names its own
    # applicant; when that contradicts the driver on a field both sides
    # have, the report is never filed — the step goes to ``error`` with an
    # activity entry saying why, and the recruiter re-orders after Undo.
    # Skipped entirely on a core without the header fields (pin window).
    mismatched = _identity_mismatch(report, driver)
    if mismatched:
        logger.error(
            "starpoint_mvr_report_identity_mismatch",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
            fields=mismatched,
        )
        driver.mvr_status = "error"
        driver.mvr_result = None
        driver.mvr_completed_at = datetime.now(UTC)
        driver.mvr_report_url = None
        await driver.save(db)
        await _record_identity_mismatch(db, driver, mismatched)
        return

    if mvr_status == "pending":
        # derive_mvr_verdict returns this for report.is_pending_placeholder —
        # leave the driver (and any prior document) untouched; the next pass
        # re-polls and picks up the real report once it lands. Never derived
        # from "a PDF exists" alone (a Pending order also returns this
        # placeholder).
        logger.warning(
            "starpoint_mvr_completion_placeholder_despite_complete_status",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
        )
        return

    # 5. Attach only now that the PDF is known not to be the placeholder —
    # attached only when not already attached so a retry after a mid-flow
    # crash does not create a second document. Wrapped in a SAVEPOINT so a
    # failed flush here (e.g. S3 upload succeeded, EntityDocument flush
    # didn't) can't poison the verdict write below: attach_screening_report
    # only flushes, it never commits, so a plain exception here would leave
    # the failed insert pending in the same transaction as driver.save().
    if pdf_bytes and not driver.mvr_report_document_id:
        # Captured before the SAVEPOINT: a rollback there expires every
        # attribute the nested transaction touched — including ones only
        # *read* inside it, like driver.last_name for the filename below —
        # so reading driver.id/mvr_order_id from the except handler would
        # issue a lazy SELECT with no await context and raise
        # ``MissingGreenlet``. These locals are the only safe way to log
        # which driver/order failed.
        driver_id = driver.id
        order_id = driver.mvr_order_id
        try:
            async with db.begin_nested():
                filename = f"MVR_{driver.last_name}_{driver.mvr_order_id}.pdf"
                _, doc_id = await attach_screening_report(
                    db,
                    driver,
                    pdf_bytes,
                    document_type=MVR_REPORT_DOC_TYPE,
                    filename=filename,
                    uploaded_by_id=None,  # poller/refresh-initiated, no user actor
                )
                driver.mvr_report_document_id = doc_id
            await driver.save(db)
        except Exception:
            # Only *assign* (never read) the dirty attribute here, to put
            # the in-memory object back in a known, correct state: no
            # document was actually attached, whatever the savepoint left
            # behind.
            driver.mvr_report_document_id = None
            logger.error(
                "starpoint_mvr_pdf_attach_failed",
                driver_id=driver_id,
                order_id=order_id,
                exc_info=True,
            )

    driver.mvr_status = mvr_status
    driver.mvr_result = mvr_result
    driver.mvr_completed_at = datetime.now(UTC)
    # Never a durable report URL for StarPoint — see the module docstring.
    driver.mvr_report_url = None
    await driver.save(db)

    # 6. AI review + notification. send_notification=True is correct here
    # (and only here / the poller / refresh_mvr_status): this is a genuine
    # order path with a real mvr_ordered_at, unlike screening_document_link_service's
    # ENG-444 backfill path, which cannot tell whether a screening was ever
    # ordered for the document it is re-analysing.
    if mvr_status in ("clear", "review"):
        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        run_screening_ai_review.delay(
            driver_id=driver.id,
            screening_type="mvr",
            send_notification=True,
            document_id=driver.mvr_report_document_id,
        )
    else:
        # "report_ready" — Complete per the portal and the real PDF IS
        # attached above, but our parser could not read it. This is the
        # platform's existing TazWorks/AccuSource meaning of report_ready
        # ("report on file, verdict not yet recorded"): the screening AI
        # review picks it up from the attached document and records
        # clear/consider, exactly as it does for a TazWorks report. Never
        # notify with passed=False here — notify_screening_complete renders
        # that as "🚩 flagged" and no result has been determined; only the
        # poller's aged-out ``error`` path notifies that way.
        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        logger.warning(
            "starpoint_mvr_report_unparsed_needs_review",
            driver_id=driver.id,
            order_id=driver.mvr_order_id,
        )
        if driver.mvr_report_document_id:
            run_screening_ai_review.delay(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=True,
                document_id=driver.mvr_report_document_id,
            )

    # 7. Pipeline effects — reuse the same calls as
    # webhooks.py::_process_tazworks_order_completed:390-439. A human who
    # already closed this step (or already moved the candidate) takes
    # precedence over a late poll, so these only fire while the result is
    # still the live hiring signal.
    if mvr_status in ("clear", "review"):
        try:
            fire_pipeline_effects = (
                await hiring_service.should_auto_advance_after_mvr_completion(
                    db, candidate=driver
                )
            )
        except Exception:
            # Fail closed: never move a candidate on an unverifiable state.
            logger.warning(
                "starpoint_mvr_completion_gate_failed",
                driver_id=driver.id,
                order_id=driver.mvr_order_id,
                exc_info=True,
            )
            fire_pipeline_effects = False

        if fire_pipeline_effects:
            try:
                await hiring_service.maybe_auto_send_insurance_notification(
                    db,
                    candidate=driver,
                    trigger_step="mvr",
                )
            except Exception:
                logger.warning(
                    "starpoint_insurance_auto_send_failed_after_mvr",
                    driver_id=driver.id,
                    exc_info=True,
                )

            try:
                await hiring_service.maybe_auto_advance(
                    db,
                    candidate=driver,
                    trigger_step="mvr",
                )
            except Exception:
                logger.warning(
                    "starpoint_auto_advance_failed_after_mvr",
                    driver_id=driver.id,
                    exc_info=True,
                )

    # Opportunistic composite score recompute — unconditional on the
    # terminal status reached, mirroring the TazWorks template.
    try:
        from src.workers.tasks.driver_scoring_sync import recompute_driver_score

        recompute_driver_score.delay(driver.id)
    except Exception:
        logger.warning(
            "starpoint_composite_score_recompute_dispatch_failed",
            driver_id=driver.id,
            exc_info=True,
        )

    logger.info(
        "starpoint_mvr_order_completed",
        driver_id=driver.id,
        order_id=driver.mvr_order_id,
        mvr_status=mvr_status,
    )


__all__ = ["complete_starpoint_mvr"]


def _identity_mismatch(report: Any, driver: Driver) -> list[str]:
    """Fields on which the report contradicts the driver, or ``[]``.

    ``report`` is ``None`` when the PDF could not be parsed (nothing to
    compare), and the comparison itself lives in core — an older core pin
    without it means no check, never a refusal.
    """
    if report is None:
        return []
    try:
        from fleetmule_core.integrations.starpoint.parse import (
            report_identity_mismatch,
        )
    except ImportError:  # pragma: no cover - older fleetmule-core pin
        return []
    return report_identity_mismatch(
        report,
        date_of_birth=getattr(driver, "date_of_birth", None),
        license_number=getattr(driver, "license_number", None),
    )


async def _record_identity_mismatch(
    db: AsyncSession, driver: Driver, mismatched: list[str]
) -> None:
    """Explain the ``error`` in the candidate's activity history — the one
    place a recruiter looks — without writing either side's values."""
    from fleetmule_core.models.candidate import CandidateActivity

    labels = {"date_of_birth": "date of birth", "license_number": "licence number"}
    what = " and ".join(labels.get(f, f) for f in mismatched)
    activity = CandidateActivity(
        driver_id=driver.id,
        type="mvr_report_identity_mismatch",
        description=(
            f"StarPoint order {driver.mvr_order_id} returned a report whose "
            f"{what} does not match this candidate, so it was not filed. "
            "Undo the MVR step and re-run it to place a fresh order."
        ),
        metadata_={"order_id": driver.mvr_order_id, "fields": mismatched},
        actor_id=None,
    )
    await activity.save(db)
