"""Celery task: AI screening review + notification dispatch.

Called by webhook handlers and pipeline endpoints when a screening result
arrives.  Runs the AI review, stores the summary on the driver, records
usage, and fires the screening-complete notification (with or without
the AI summary on failure).
"""

from __future__ import annotations

from typing import Any

import structlog
from celery.exceptions import SoftTimeLimitExceeded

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
) -> None:
    """Run AI screening review and optionally send notification."""
    run_async(
        _run_screening_ai_review_async(
            driver_id, screening_type, send_notification, document_id
        )
    )


async def _run_screening_ai_review_async(
    driver_id: int,
    screening_type: str,
    send_notification: bool,
    document_id: int | None = None,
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

        ai_summary: str | None = None
        ai_decision: str | None = None

        # Skip AI call if no meaningful screening data exists
        if not screening_data or all(v is None for v in screening_data.values()):
            # Fallback: try document-based review if a document_id was provided
            if document_id:
                doc_bytes, doc_media_types = await _download_document_files(
                    db, document_id, client_id=driver.client_id
                )
                if doc_bytes:
                    # Same exception strategy as the provider-data branch
                    # (L269-283): if Gemini fails, the notification still
                    # fires without a summary.  Partial-commit risk: if
                    # driver.save() succeeds but record_usage() raises,
                    # we have a committed review but unrecorded usage —
                    # accepted trade-off, same as provider-data path.
                    try:
                        (
                            review_result,
                            input_tokens,
                            output_tokens,
                        ) = await review_screening_document(
                            google_api_key=google_api_key,
                            candidate_name=candidate_name,
                            screening_type=screening_type,
                            document_bytes=doc_bytes,
                            document_media_types=doc_media_types,
                            carrier_requirements=carrier_requirements,
                        )

                        reviews = dict(driver.ai_screening_reviews or {})
                        reviews[screening_type] = {
                            "summary": review_result.summary,
                            "decision": review_result.decision,
                            "key_findings": review_result.key_findings,
                            "risk_factors": review_result.risk_factors,
                            "reviewed_at": datetime.now(UTC).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                            "model": MODEL_NAME,
                        }
                        driver.ai_screening_reviews = reviews
                        flag_modified(driver, "ai_screening_reviews")

                        if review_result.decision == "flag_for_review":
                            _apply_ai_flag(driver, screening_type)
                        elif review_result.decision == "pass":
                            _apply_ai_pass(driver, screening_type)

                        await driver.save(db)

                        ai_summary = review_result.summary
                        ai_decision = review_result.decision

                        await record_usage(
                            db=db,
                            carrier_id=driver.client_id,
                            user_id=None,
                            category=CATEGORY_DOCUMENT_AI,
                            source=SOURCE_SCREENING_REVIEW,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            model_spec=MODEL_NAME,
                        )

                        logger.info(
                            "screening_document_review_completed",
                            driver_id=driver_id,
                            screening_type=screening_type,
                            decision=ai_decision,
                            document_id=document_id,
                        )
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
            else:
                logger.warning(
                    "screening_ai_review_no_data",
                    driver_id=driver_id,
                    screening_type=screening_type,
                )

            # Send notification if requested (with or without AI summary)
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
            return

        try:
            review_result, input_tokens, output_tokens = await review_screening(
                google_api_key=google_api_key,
                candidate_name=candidate_name,
                screening_type=screening_type,
                screening_data=screening_data,
                carrier_requirements=carrier_requirements,
            )

            reviews = dict(driver.ai_screening_reviews or {})
            reviews[screening_type] = {
                "summary": review_result.summary,
                "decision": review_result.decision,
                "key_findings": review_result.key_findings,
                "risk_factors": review_result.risk_factors,
                "reviewed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model": MODEL_NAME,
            }
            driver.ai_screening_reviews = reviews
            flag_modified(driver, "ai_screening_reviews")

            # Auto-update step status based on AI decision
            if review_result.decision == "flag_for_review":
                _apply_ai_flag(driver, screening_type)
            elif review_result.decision == "pass":
                _apply_ai_pass(driver, screening_type)

            await driver.save(db)

            ai_summary = review_result.summary
            ai_decision = review_result.decision

            await record_usage(
                db=db,
                carrier_id=driver.client_id,
                user_id=None,
                category=CATEGORY_DOCUMENT_AI,
                source=SOURCE_SCREENING_REVIEW,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model_spec=MODEL_NAME,
            )

            logger.info(
                "screening_ai_review_completed",
                driver_id=driver_id,
                screening_type=screening_type,
                decision=ai_decision,
            )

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
