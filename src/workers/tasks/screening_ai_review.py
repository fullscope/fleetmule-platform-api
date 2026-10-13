"""Celery task: AI screening review + notification dispatch.

Called by webhook handlers and pipeline endpoints when a screening result
arrives.  Runs the AI review, stores the summary on the driver, records
usage, and fires the screening-complete notification (with or without
the AI summary on failure).

``source`` records where the review was triggered from ("ordered" — the
default, used by webhook/pipeline callers — or "document", used by
``link_and_dispatch_screening_review`` for manually uploaded reports) and is
persisted alongside the review JSON so the frontend can label the review
appropriately.

After the review is saved (and the notification block above it has run — a
best-effort step, not the durability guarantee: it only executes when
``send_notification`` is ``True``, which is *not* the case on the document
upload path), an MVR/PSP review that actually produced a result dispatches
``recompute_driver_score`` for the driver so the composite score reflects
the freshly-stored AI sub-score. This is best-effort and happens last. The
guarantee that the recompute worker never reads an uncommitted row comes
from ``driver.save(db)`` in the result-storage block above (``CRUDMixin.save``
commits internally) and from ``record_usage``'s own internal save/commit,
both of which have already run by the time this dispatch is reached — not
from the notification block's ``db.commit()``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import structlog
from celery.exceptions import SoftTimeLimitExceeded

from src.services import agent_work
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.screening_ai_review.run_screening_ai_review",
    soft_time_limit=120,
    time_limit=150,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_screening_ai_review(
    driver_id: int,
    screening_type: str,
    send_notification: bool = True,
    document_id: int | None = None,
    source: str = "ordered",
) -> None:
    """Run AI screening review and optionally send notification."""
    run_async(
        _run_screening_ai_review_async(
            driver_id, screening_type, send_notification, document_id, source
        )
    )


async def _run_screening_ai_review_async(
    driver_id: int,
    screening_type: str,
    send_notification: bool,
    document_id: int | None = None,
    source: str = "ordered",
) -> None:
    from datetime import UTC, datetime

    from fleetmule_core.models.driver import Driver
    from fleetmule_core.services.screening_review import (
        MODEL_NAME,
        review_screening,
        review_screening_document,
    )
    from fleetmule_core.services.usage.constants import (
        CATEGORY_DOCUMENT_AI,
        SOURCE_SCREENING_REVIEW,
    )
    from fleetmule_core.services.usage.usage_service import record_usage
    from sqlalchemy.orm.attributes import flag_modified
    from sqlmodel import select

    from src.settings.settings import get_settings

    settings = get_settings()

    google_api_key: str | None = None
    if settings.GOOGLE_API_KEY is not None:
        google_api_key = settings.GOOGLE_API_KEY.get_secret_value()
    if not google_api_key and settings.AGENTS_CONFIG:
        google_api_key = settings.AGENTS_CONFIG.get("google_api_key")

    if not google_api_key:
        logger.error("screening_ai_review_no_api_key", driver_id=driver_id)
        if send_notification:
            await _send_notification_only(driver_id, screening_type)
        return

    async with get_async_db() as db:
        result = await db.execute(select(Driver).where(Driver.id == driver_id))
        driver = result.scalar_one_or_none()
        if not driver:
            logger.warning("screening_ai_review_driver_not_found", driver_id=driver_id)
            return

        # Get carrier requirements
        carrier_requirements: str | None = None
        if driver.client_id:
            from fleetmule_core.models.carrier import Carrier

            carrier_result = await db.execute(
                select(Carrier).where(Carrier.id == driver.client_id)
            )
            carrier = carrier_result.scalar_one_or_none()
            if carrier and carrier.settings:
                hr = carrier.settings.get("hiring_requirements")
                if isinstance(hr, dict):
                    carrier_requirements = hr.get(screening_type)
                elif isinstance(hr, str):
                    carrier_requirements = hr  # backward compat

        screening_data = _assemble_screening_data(driver, screening_type)
        candidate_name = f"{driver.first_name} {driver.last_name}"
        has_screening_data = bool(
            screening_data and not all(v is None for v in screening_data.values())
        )

        ai_summary: str | None = None
        ai_decision: str | None = None

        # Auto-resolve document_id from driver FK if not explicitly passed
        if not document_id:
            document_id = _resolve_document_id(driver, screening_type)

        # ------------------------------------------------------------------
        # Review path selection: prefer document (PDF) when available so
        # the AI sees the actual violations/accidents rather than metadata.
        # Fall back to text-only review if the document is unavailable.
        # ------------------------------------------------------------------
        used_document = False
        review_result = None
        input_tokens = 0
        output_tokens = 0
        # The model that answered (differs from ``MODEL_NAME`` after a fallback).
        answered_by: str | None = None
        review_cost: Decimal | None = None

        if document_id:
            doc_bytes, doc_media_types = await _download_document_files(
                db, document_id, client_id=driver.client_id
            )
            if doc_bytes:
                try:
                    outcome = await review_screening_document(
                        google_api_key=google_api_key,
                        candidate_name=candidate_name,
                        screening_type=screening_type,
                        document_bytes=doc_bytes,
                        document_media_types=doc_media_types,
                        carrier_requirements=carrier_requirements,
                    )
                    review_result, input_tokens, output_tokens = outcome
                    answered_by = getattr(outcome, "model_spec", None)
                    review_cost = getattr(outcome, "cost", None)
                    used_document = True
                except SoftTimeLimitExceeded:
                    raise
                except Exception:
                    logger.error(
                        "screening_document_review_failed",
                        driver_id=driver_id,
                        screening_type=screening_type,
                        document_id=document_id,
                        exc_info=True,
                    )
            else:
                logger.warning(
                    "screening_ai_review_document_download_failed",
                    driver_id=driver_id,
                    document_id=document_id,
                )

        # Fall back to text-only review when document path was not used
        if not used_document:
            if not has_screening_data:
                logger.warning(
                    "screening_ai_review_no_data",
                    driver_id=driver_id,
                    screening_type=screening_type,
                )
                if send_notification:
                    from fleetmule_core.services.notification_service import (
                        notify_screening_complete,
                    )

                    passed = _determine_passed(driver, screening_type)
                    await notify_screening_complete(
                        client_id=driver.client_id,
                        candidate_id=driver.id,
                        candidate_name=candidate_name,
                        screening_type=_screening_type_label(screening_type),
                        passed=passed,
                        db=db,
                        ai_summary=None,
                    )
                    await db.commit()
                return

            try:
                outcome = await review_screening(
                    google_api_key=google_api_key,
                    candidate_name=candidate_name,
                    screening_type=screening_type,
                    screening_data=screening_data,
                    carrier_requirements=carrier_requirements,
                )
                review_result, input_tokens, output_tokens = outcome
                answered_by = getattr(outcome, "model_spec", None)
                review_cost = getattr(outcome, "cost", None)
            except SoftTimeLimitExceeded:
                raise  # Let Celery's retry machinery handle timeouts
            except Exception:
                # Intentionally swallowed: notification MUST fire even when AI
                # fails.  The task-level autoretry_for handles infrastructure
                # errors (DB down, import errors) that occur *outside* this
                # try block; AI transient errors are accepted as graceful
                # degradation — the notification still goes out without a
                # summary.
                logger.error(
                    "screening_ai_review_failed",
                    driver_id=driver_id,
                    screening_type=screening_type,
                    exc_info=True,
                )

        # ------------------------------------------------------------------
        # Common result-storage path (document or text-only review)
        # ------------------------------------------------------------------
        if review_result is not None:
            reviews = dict(driver.ai_screening_reviews or {})
            reviews[screening_type] = {
                "summary": review_result.summary,
                "decision": review_result.decision,
                "key_findings": review_result.key_findings,
                "risk_factors": review_result.risk_factors,
                "score": review_result.score,
                "reviewed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model": answered_by or MODEL_NAME,
                "document_id": document_id if used_document else None,
                "source": source,
            }
            driver.ai_screening_reviews = reviews
            flag_modified(driver, "ai_screening_reviews")

            # Persist sub-score directly on driver model for composite score computation
            if screening_type == "mvr" and review_result.score is not None:
                driver.safety_score_mvr = review_result.score
            elif screening_type == "psp" and review_result.score is not None:
                driver.safety_score_psp = review_result.score

            if review_result.decision == "flag_for_review":
                _apply_ai_flag(driver, screening_type)
            elif review_result.decision == "pass":
                _apply_ai_pass(driver, screening_type)

            await driver.save(db)

            ai_summary = review_result.summary
            ai_decision = review_result.decision

            # Auto-close any open AI task tracking this screening (e.g. "verify
            # MVR") once it passes. A flagged result still needs a human, so leave
            # those tasks open. Best-effort — never fail the review.
            if ai_decision == "pass":
                try:
                    from fleetmule_core.services.task_autoclose_service import (
                        maybe_autoclose_for_entity,
                    )

                    await maybe_autoclose_for_entity(
                        db,
                        client_id=driver.client_id,
                        entity_type="driver",
                        entity_id=driver_id,
                        signal=f"screening:{screening_type}",
                    )
                except Exception:
                    logger.warning(
                        "screening_task_autoclose_failed",
                        driver_id=driver_id,
                        screening_type=screening_type,
                        exc_info=True,
                    )
            elif ai_decision == "flag_for_review":
                # The other half of the same rule: a pass closes the work, a
                # flag creates it. Until now a flagged screening only changed a
                # status field, so it waited for somebody to notice the flag on
                # the candidate's page.
                #
                # Best-effort, like the auto-close above — a screening review
                # must not fail because a task could not be written.
                try:
                    created = await agent_work.create_flagged_screening_task(
                        db,
                        driver=driver,
                        screening_type=screening_type,
                        document_id=document_id,
                        summary=ai_summary,
                    )
                    if created:
                        await db.commit()
                except Exception:
                    # Roll back before carrying on. A failed flush leaves the
                    # session unusable, and the usage record written just below
                    # would fail too — turning "the task could not be created"
                    # into "the review was never billed".
                    await db.rollback()
                    logger.warning(
                        "screening_flag_task_failed",
                        driver_id=driver_id,
                        screening_type=screening_type,
                        exc_info=True,
                    )

            await record_usage(
                db=db,
                carrier_id=driver.client_id,
                user_id=None,
                category=CATEGORY_DOCUMENT_AI,
                source=SOURCE_SCREENING_REVIEW,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model_spec=answered_by or MODEL_NAME,
                cost_usd=review_cost,
            )

            logger.info(
                "screening_ai_review_completed",
                driver_id=driver_id,
                screening_type=screening_type,
                decision=ai_decision,
                used_document=used_document,
                document_id=document_id,
            )

        if send_notification:
            from fleetmule_core.services.notification_service import (
                notify_screening_complete,
            )

            passed = _determine_passed(driver, screening_type)

            await notify_screening_complete(
                client_id=driver.client_id,
                candidate_id=driver.id,
                candidate_name=candidate_name,
                screening_type=_screening_type_label(screening_type),
                passed=passed,
                db=db,
                ai_summary=ai_summary,
            )
            await db.commit()

        # Recompute the composite driver score once the review is durably
        # persisted. Durability here does NOT come from the db.commit() in
        # the `if send_notification:` block above — that block (and its
        # commit) is skipped entirely on the document-upload path, which
        # always passes send_notification=False. It comes from
        # `driver.save(db)` in the result-storage block earlier in this
        # function (CRUDMixin.save commits internally) and from
        # `record_usage`'s own internal save/commit — both already ran by
        # the time we reach here, so the recompute worker never reads an
        # uncommitted row regardless of send_notification. Only MVR/PSP
        # reviews feed a sub-score; clearinghouse/cdl_review never do.
        if review_result is not None and screening_type in ("mvr", "psp"):
            try:
                from src.workers.tasks.driver_scoring_sync import (
                    recompute_driver_score,
                )

                recompute_driver_score.delay(driver_id)
            except Exception:
                logger.warning(
                    "screening_ai_review_recompute_dispatch_failed",
                    driver_id=driver_id,
                    screening_type=screening_type,
                    exc_info=True,
                )


async def _download_document_files(
    db: Any, document_id: int, client_id: int | None = None
) -> tuple[list[bytes], list[str]]:
    """Download all files for a document from S3.

    Args:
        db: AsyncSession.
        document_id: EntityDocument primary key.
        client_id: Optional tenant filter — when provided, the query also
            checks ``EntityDocument.client_id`` to prevent cross-tenant
            document access.

    Returns:
        Tuple of (file_bytes_list, media_types_list).
    """
    import asyncio

    from fleetmule_core.integrations.s3 import get_s3_service
    from fleetmule_core.models.document import EntityDocument
    from sqlalchemy.orm import selectinload
    from sqlmodel import select

    filters = [EntityDocument.id == document_id]
    if client_id is not None:
        filters.append(EntityDocument.client_id == client_id)

    result = await db.execute(
        select(EntityDocument)
        .where(*filters)
        .options(selectinload(EntityDocument.files))
    )
    doc = result.scalar_one_or_none()
    if not doc or not doc.files:
        return [], []

    s3_service = get_s3_service()
    doc_bytes: list[bytes] = []
    media_types: list[str] = []
    for f in doc.files:
        data = await asyncio.to_thread(s3_service.download_file, f.s3_key)
        if data:
            doc_bytes.append(data)
            media_types.append(f.mime_type or "application/pdf")
    return doc_bytes, media_types


async def _send_notification_only(driver_id: int, screening_type: str) -> None:
    """Fallback: send notification without AI summary when API key is missing."""
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.services.notification_service import notify_screening_complete
    from sqlmodel import select

    async with get_async_db() as db:
        result = await db.execute(select(Driver).where(Driver.id == driver_id))
        driver = result.scalar_one_or_none()
        if not driver:
            return

        passed = _determine_passed(driver, screening_type)
        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type=_screening_type_label(screening_type),
            passed=passed,
            db=db,
        )
        await db.commit()


def _screening_type_label(screening_type: str) -> str:
    """Map internal step ID to human-readable label for notifications."""
    return {
        "mvr": "MVR",
        "clearinghouse": "Clearinghouse",
        "psp": "PSP",
        "cdl_review": "CDL Review",
    }.get(screening_type, screening_type.upper())


def _determine_passed(driver: Any, screening_type: str) -> bool:
    """Determine if the screening result is a pass based on driver fields."""
    if screening_type == "mvr":
        # Check primary TazWorks field; fall back to legacy Checkr field
        status = driver.mvr_status or getattr(driver, "checkr_mvr_status", None)
        return status == "clear"
    if screening_type == "clearinghouse":
        from fleetmule_core.models.driver import ClearinghouseResult

        return driver.clearinghouse_result == ClearinghouseResult.not_prohibited
    if screening_type == "psp":
        return driver.psp_status == "clear"
    return True


def _apply_ai_flag(driver: Any, screening_type: str) -> None:
    """Set the step status to flagged when AI finds issues.

    For MVR/PSP: sets result to "review" so the UI shows the flag.
    For CDL: always sets "failed" (no external provider to conflict with).
    For Clearinghouse: no-op — status comes from FMCSA, AI summary in
    the UI is the primary signal.
    """
    if screening_type == "mvr":
        driver.mvr_result = "review"
        if driver.mvr_status == "report_ready":
            driver.mvr_status = "consider"
    elif screening_type == "psp":
        driver.psp_result = "review"
    elif screening_type == "clearinghouse":
        pass  # Status comes from FMCSA; AI summary is the signal
    elif screening_type == "cdl_review":
        driver.cdl_review_status = "failed"


def _apply_ai_pass(driver: Any, screening_type: str) -> None:
    """Clear a previous AI flag when a re-run passes.

    For MVR/PSP: clears a previous AI-set "review" result.
    For CDL: always sets "verified".
    For Clearinghouse: no-op — status comes from FMCSA.
    """
    if screening_type == "mvr":
        if driver.mvr_result == "review":
            driver.mvr_result = "pass"
        elif driver.mvr_result is None and driver.mvr_status == "report_ready":
            driver.mvr_result = "pass"
        if driver.mvr_status == "report_ready":
            driver.mvr_status = "clear"
    elif screening_type == "psp":
        if driver.psp_result == "review":
            driver.psp_result = "pass"
    elif screening_type == "clearinghouse":
        pass  # Status comes from FMCSA; AI summary is the signal
    elif screening_type == "cdl_review":
        driver.cdl_review_status = "verified"
        driver.cdl_review_notes = None


def _assemble_screening_data(driver: Any, screening_type: str) -> dict:
    """Assemble screening data dict from driver model fields."""
    if screening_type == "mvr":
        return {
            "provider": driver.mvr_provider,
            "status": driver.mvr_status,
            "result": driver.mvr_result,
            "ordered_at": str(driver.mvr_ordered_at) if driver.mvr_ordered_at else None,
            "completed_at": (
                str(driver.mvr_completed_at) if driver.mvr_completed_at else None
            ),
            "report_url": driver.mvr_report_url,
            "license_number": driver.license_number,
            "license_state": driver.license_state,
            "license_class": driver.license_class,
            "license_expiry": (
                str(driver.license_expiry) if driver.license_expiry else None
            ),
        }
    if screening_type == "clearinghouse":
        return {
            "status": (
                str(driver.clearinghouse_status)
                if driver.clearinghouse_status
                else None
            ),
            "result": (
                str(driver.clearinghouse_result)
                if driver.clearinghouse_result
                else None
            ),
            "query_type": (
                str(driver.clearinghouse_query_type)
                if driver.clearinghouse_query_type
                else None
            ),
            "queried_at": (
                str(driver.clearinghouse_queried_at)
                if driver.clearinghouse_queried_at
                else None
            ),
            "completed_at": (
                str(driver.clearinghouse_completed_at)
                if driver.clearinghouse_completed_at
                else None
            ),
            "query_id": driver.clearinghouse_query_id,
        }
    if screening_type == "psp":
        return {
            "provider": driver.psp_provider,
            "status": driver.psp_status,
            "result": driver.psp_result,
            "ordered_at": str(driver.psp_ordered_at) if driver.psp_ordered_at else None,
            "completed_at": (
                str(driver.psp_completed_at) if driver.psp_completed_at else None
            ),
            "inspection_count": driver.psp_inspection_count,
            "violation_count": driver.psp_violation_count,
            "crash_count": driver.psp_crash_count,
            "oos_rate": str(driver.psp_oos_rate) if driver.psp_oos_rate else None,
        }
    return {}


# FK shortcuts: screening_type → driver model field holding entity_document.id
_STEP_DOC_FK: dict[str, str] = {
    "mvr": "mvr_report_document_id",
    "psp": "psp_report_document_id",
}


def _resolve_document_id(driver: Any, screening_type: str) -> int | None:
    """Try to find a document_id from the driver's FK field."""
    fk_field = _STEP_DOC_FK.get(screening_type)
    return getattr(driver, fk_field, None) if fk_field else None
