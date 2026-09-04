"""Overlay AI field-detection jobs — Redis-backed state + background runner.

POST /ai-detect-overlay validates the PDF and returns immediately with a
``job_id``. The long Claude vision work runs in a FastAPI background task
(local/dev/test) or a Celery worker (staging/prod). The editor polls
GET /ai-detect-overlay/{job_id} for per-page progress.

Keys:
    overlay_ai:job:{job_id}         — JSON job state, 2-hour TTL
    overlay_ai:user:{user_id}       — set of the user's recent job ids
    overlay_ai:carrier:{client_id}  — set of the carrier's recent job ids
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import BackgroundTasks
from redis.asyncio import Redis
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import get_settings

logger = structlog.get_logger(__name__)

JOB_KEY = "overlay_ai:job:{job_id}"
USER_JOBS_KEY = "overlay_ai:user:{user_id}"
CARRIER_JOBS_KEY = "overlay_ai:carrier:{client_id}"

JOB_TTL_SECONDS = 2 * 3600
USER_INDEX_TTL_SECONDS = 2 * 3600
MAX_ACTIVE_PER_USER = 3
MAX_ACTIVE_PER_CARRIER = 8

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
ACTIVE_STATUSES = (STATUS_QUEUED, STATUS_RUNNING)

PUBLIC_JOB_KEYS = (
    "job_id",
    "status",
    "page_count",
    "pages",
    "stage",
    "message",
    "current_page_index",
    "error",
    "result",
)

ALLOWED_S3_PREFIXES = ("esign/", "clients/")


class OverlayAiJobError(Exception):
    """API-facing job error with an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def make_redis() -> Redis:
    """Fresh async Redis client for job state. Caller must ``aclose()`` it."""
    url = get_settings().REDIS_URL
    if not url:
        raise OverlayAiJobError(
            503,
            "Background detection is temporarily unavailable (Redis is not configured).",
        )
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


def pending_pages(page_count: int) -> list[dict[str, Any]]:
    return [
        {"page_index": index, "status": "pending", "field_count": None}
        for index in range(max(page_count, 0))
    ]


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    """Strip internal fields before returning job state to the client."""
    return {key: job.get(key) for key in PUBLIC_JOB_KEYS}


def run_overlay_ai_detect_inline() -> bool:
    """Run detection in the API process for local/dev/test (no Celery worker)."""
    return get_settings().ENV in ("dev", "test")


async def load_job(redis: Redis, job_id: str) -> dict[str, Any] | None:
    raw = await redis.get(JOB_KEY.format(job_id=job_id))
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("overlay_ai_job_unreadable", job_id=job_id)
        return None


async def save_job(redis: Redis, job: dict[str, Any]) -> None:
    await redis.set(
        JOB_KEY.format(job_id=job["job_id"]),
        json.dumps(job),
        ex=JOB_TTL_SECONDS,
    )


async def update_job(redis: Redis, job_id: str, **fields: Any) -> dict[str, Any] | None:
    job = await load_job(redis, job_id)
    if job is None:
        return None
    job.update(fields)
    await save_job(redis, job)
    return job


async def count_active_jobs_in_index(redis: Redis, index_key: str) -> int:
    job_ids = sorted(await redis.smembers(index_key))
    if not job_ids:
        return 0

    raw_states = await redis.mget([JOB_KEY.format(job_id=j) for j in job_ids])
    active = 0
    stale: list[str] = []
    for job_id, raw in zip(job_ids, raw_states, strict=True):
        status = None
        if raw is not None:
            try:
                status = json.loads(raw).get("status")
            except (TypeError, ValueError):
                logger.warning("overlay_ai_job_unreadable", job_id=job_id)
        if status in ACTIVE_STATUSES:
            active += 1
        else:
            stale.append(job_id)

    if stale:
        await redis.srem(index_key, *stale)
    return active


async def count_active_jobs(redis: Redis, user_id: int) -> int:
    return await count_active_jobs_in_index(
        redis, USER_JOBS_KEY.format(user_id=user_id)
    )


async def count_active_carrier_jobs(redis: Redis, client_id: int) -> int:
    if client_id <= 0:
        return 0
    return await count_active_jobs_in_index(
        redis, CARRIER_JOBS_KEY.format(client_id=client_id)
    )


def validate_s3_key(
    s3_key: str,
    *,
    tenant_prefixes: tuple[str, ...] | None = None,
) -> None:
    """Reject path traversal, unknown prefixes, and cross-tenant keys."""
    if not s3_key or ".." in s3_key or not s3_key.startswith(ALLOWED_S3_PREFIXES):
        raise OverlayAiJobError(400, "Invalid PDF reference.")
    if tenant_prefixes and not any(s3_key.startswith(p) for p in tenant_prefixes):
        raise OverlayAiJobError(
            403,
            "Access denied: S3 key does not belong to this carrier.",
        )


def tenant_prefixes_for_client(client_id: int) -> tuple[str, ...]:
    return (
        f"clients/{client_id}/",
        f"esign/{client_id}/",
        f"esign/attachments/{client_id}/",
    )


async def apply_progress(redis: Redis, job_id: str, event: dict[str, Any]) -> None:
    """Merge a detection progress event into the stored job."""
    job = await load_job(redis, job_id)
    if job is None:
        return

    pages = list(job.get("pages") or [])
    page_map = {int(page["page_index"]): page for page in pages}
    page_indexes = [int(idx) for idx in (event.get("page_indexes") or [])]
    page_status = event.get("page_status")
    field_counts = {
        int(page): int(count)
        for page, count in (event.get("field_counts") or {}).items()
    }

    if page_status:
        for idx in page_indexes:
            page = page_map.get(idx)
            if page is None:
                page = {"page_index": idx, "status": page_status, "field_count": None}
                pages.append(page)
                page_map[idx] = page
            else:
                page["status"] = page_status
            if idx in field_counts:
                page["field_count"] = field_counts[idx]
        pages.sort(key=lambda page: int(page["page_index"]))

    updates: dict[str, Any] = {
        "pages": pages,
        "stage": event.get("stage", job.get("stage")),
        "message": event.get("message", job.get("message")),
    }
    if event.get("page_count") is not None:
        updates["page_count"] = int(event["page_count"])
        if not pages:
            updates["pages"] = pending_pages(int(event["page_count"]))
    if "current_page_index" in event:
        updates["current_page_index"] = event.get("current_page_index")
    await update_job(redis, job_id, **updates)


def _overlay_result(
    overlay_config: dict,
    detect_meta: dict,
) -> dict[str, Any]:
    fields_count = (
        len(overlay_config.get("fields", {}))
        + len(overlay_config.get("checkboxes", {}))
        + len(overlay_config.get("signatures", {}))
    )
    return {
        "overlay_config": overlay_config,
        "detected_fields_count": fields_count,
        "pages_analyzed": overlay_config.get("page_count", 0),
        "field_summary": detect_meta.get("field_summary"),
        "page_dimensions": detect_meta.get("page_dimensions"),
        "field_metadata": detect_meta.get("field_metadata"),
        "geometry_snap": detect_meta.get("geometry_snap"),
        # Partial-result diagnostics: pages the run gave up on. The detector has
        # always produced these; they were dropped here so the editor could not
        # tell a complete run from a truncated one.
        "timed_out_pages": detect_meta.get("timed_out_pages") or [],
        "skipped_pages": detect_meta.get("skipped_pages") or [],
        "engine": detect_meta.get("engine"),
    }


async def _record_usage(
    *,
    client_id: int,
    user_id: int,
    input_tokens: int,
    output_tokens: int,
) -> None:
    if client_id <= 0:
        return
    if input_tokens <= 0 and output_tokens <= 0:
        return
    try:
        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_DOCUMENT_AI,
            SOURCE_DOC_EXTRACTION,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            record_usage,
        )

        from src.services.overlay_ai_service import OVERLAY_AI_MODEL_SPEC
        from src.workers.async_bridge import get_async_db
    except ImportError:
        return

    try:
        async with get_async_db() as db:
            await record_usage(
                db=db,
                carrier_id=client_id,
                user_id=user_id,
                category=CATEGORY_DOCUMENT_AI,
                source=SOURCE_DOC_EXTRACTION,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model_spec=OVERLAY_AI_MODEL_SPEC,
            )
            await db.commit()
    except Exception:
        logger.warning(
            "esign_overlay_usage_record_failed",
            carrier_id=client_id,
            exc_info=True,
        )


EXTEND_MODEL_SPEC = "extend:detect_form"
EXTEND_CREDITS_PER_PAGE = 2


async def _record_extend_usage(
    *,
    client_id: int,
    user_id: int,
    page_count: int,
) -> None:
    """Record Extend detect_form spend alongside the Claude token record.

    ``record_usage`` derives its carrier-facing ``credits`` from token counts,
    and Extend bills per page, not per token. There is no non-token quantity
    unit to write to, so this records the real USD cost via ``cost_usd`` and
    carries the page/credit counts in ``metadata``; the carrier-visible
    ``credits`` value for this record is therefore 0.
    """
    if client_id <= 0 or page_count <= 0:
        return
    try:
        from decimal import Decimal  # noqa: PLC0415

        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_DOCUMENT_AI,
            SOURCE_DOC_EXTRACTION,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            record_usage,
        )

        from src.workers.async_bridge import get_async_db
    except ImportError:
        return

    credits = page_count * EXTEND_CREDITS_PER_PAGE
    credit_usd = float(getattr(get_settings(), "EXTENDAI_CREDIT_USD", 0.0125) or 0.0)
    cost_usd = Decimal(str(round(credits * credit_usd, 6)))

    try:
        async with get_async_db() as db:
            await record_usage(
                db=db,
                carrier_id=client_id,
                user_id=user_id,
                category=CATEGORY_DOCUMENT_AI,
                source=SOURCE_DOC_EXTRACTION,
                input_tokens=0,
                output_tokens=0,
                model_spec=EXTEND_MODEL_SPEC,
                metadata={
                    "provider": "extend",
                    "operation": "detect_form",
                    "pages": page_count,
                    "credits": credits,
                    "credit_usd": credit_usd,
                },
                cost_usd=cost_usd,
            )
            await db.commit()
    except Exception:
        logger.warning(
            "esign_overlay_extend_usage_record_failed",
            carrier_id=client_id,
            exc_info=True,
        )


async def run_overlay_ai_detect_job(job_id: str) -> None:
    """Execute a queued overlay AI job and persist progress/result to Redis."""
    redis = make_redis()
    usage = {"input_tokens": 0, "output_tokens": 0}
    client_id = 0
    user_id = 0
    try:
        job = await load_job(redis, job_id)
        if job is None:
            logger.error("overlay_ai_job_missing", job_id=job_id)
            return
        if job.get("status") not in (STATUS_QUEUED, STATUS_RUNNING):
            logger.info(
                "overlay_ai_job_already_processed",
                job_id=job_id,
                status=job.get("status"),
            )
            return

        client_id = int(job.get("client_id") or 0)
        user_id = int(job.get("user_id") or 0)
        await update_job(
            redis,
            job_id,
            status=STATUS_RUNNING,
            stage="rendering",
            message="Starting field detection…",
            started_at=datetime.now(UTC).isoformat(),
        )

        from fleetmule_core.integrations.s3 import get_s3_service

        from src.services.overlay_ai_service import (
            MAX_AI_DETECT_PDF_BYTES,
            OverlayAiPageLimitExceeded,
            detect_overlay_fields,
        )

        s3_key = job["s3_key"]
        pdf_bytes = await asyncio.to_thread(get_s3_service().download_file, s3_key)
        if not pdf_bytes:
            raise OverlayAiJobError(404, "PDF file not found in storage")
        if len(pdf_bytes) > MAX_AI_DETECT_PDF_BYTES:
            raise OverlayAiJobError(
                413,
                f"PDF exceeds maximum allowed size of "
                f"{MAX_AI_DETECT_PDF_BYTES // (1024 * 1024)} MB for AI detection.",
            )

        async def on_progress(event: dict[str, Any]) -> None:
            await apply_progress(redis, job_id, event)

        overlay_config, _in_tok, _out_tok, detect_meta = await detect_overlay_fields(
            pdf_bytes=pdf_bytes,
            fields_definition=job.get("fields_definition"),
            on_progress=on_progress,
            usage=usage,
        )
        result = _overlay_result(overlay_config, detect_meta)
        await update_job(
            redis,
            job_id,
            status=STATUS_SUCCEEDED,
            stage="done",
            message="Detection complete",
            result=result,
            error=None,
            finished_at=datetime.now(UTC).isoformat(),
        )
        logger.info(
            "overlay_ai_job_succeeded",
            job_id=job_id,
            detected_fields_count=result["detected_fields_count"],
            pages_analyzed=result["pages_analyzed"],
        )
    except OverlayAiPageLimitExceeded as exc:
        await _mark_failed(redis, job_id, str(exc))
    except OverlayAiJobError as exc:
        await _mark_failed(redis, job_id, exc.detail)
    except Exception:
        logger.exception("overlay_ai_job_failed", job_id=job_id)
        await _mark_failed(
            redis,
            job_id,
            "AI overlay detection is temporarily unavailable",
        )
    finally:
        await _record_usage(
            client_id=client_id,
            user_id=user_id,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
        )
        await _record_extend_usage(
            client_id=client_id,
            user_id=user_id,
            page_count=int(usage.get("extend_pages") or 0),
        )
        await redis.aclose()


async def _mark_failed(redis: Redis, job_id: str, error: str) -> None:
    try:
        await update_job(
            redis,
            job_id,
            status=STATUS_FAILED,
            stage="error",
            message=error,
            error=error,
            finished_at=datetime.now(UTC).isoformat(),
        )
    except Exception:
        logger.error("overlay_ai_job_status_write_failed", job_id=job_id, exc_info=True)


async def enqueue_overlay_ai_detect(
    job_id: str,
    *,
    background_tasks: BackgroundTasks | None = None,
) -> None:
    """Queue detection on Celery (prod) or in-process (dev/test)."""
    if run_overlay_ai_detect_inline():
        if background_tasks is not None:
            background_tasks.add_task(run_overlay_ai_detect_job, job_id)
        else:
            asyncio.create_task(run_overlay_ai_detect_job(job_id))
        return

    try:
        from src.workers.tasks.overlay_ai_detect import (  # noqa: PLC0415
            run_overlay_ai_detect,
        )

        await asyncio.to_thread(run_overlay_ai_detect.delay, job_id)
    except Exception as exc:
        logger.exception("overlay_ai_celery_enqueue_failed", job_id=job_id)
        raise OverlayAiJobError(
            503,
            "AI overlay detection is temporarily unavailable",
        ) from exc


async def _check_usage_limits(db: AsyncSession, client_id: int) -> None:
    try:
        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_DOCUMENT_AI,
            SOURCE_DOC_EXTRACTION,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            check_count_limit,
            check_credit_limit,
        )
    except ImportError:
        return

    credit_allowed, _, _ = await check_credit_limit(db, client_id, CATEGORY_DOCUMENT_AI)
    if not credit_allowed:
        raise OverlayAiJobError(429, "Monthly Document AI credit limit reached.")
    count_allowed, _, _ = await check_count_limit(db, client_id, SOURCE_DOC_EXTRACTION)
    if not count_allowed:
        raise OverlayAiJobError(429, "Monthly document extraction limit reached.")


async def submit_overlay_ai_detect_job(
    *,
    s3_key: str,
    fields_definition: dict | None,
    user_id: int,
    client_id: int,
    background_tasks: BackgroundTasks,
    tenant_prefixes: tuple[str, ...] | None = None,
    db: AsyncSession | None = None,
    check_usage: bool = False,
) -> dict[str, Any]:
    """Validate the PDF, persist a queued job, and start background detection."""
    from src.services.overlay_ai_service import (
        MAX_AI_DETECT_PDF_BYTES,
        OverlayAiPageLimitExceeded,
        count_pdf_pages,
        get_max_ai_detect_pages,
    )

    validate_s3_key(s3_key, tenant_prefixes=tenant_prefixes)
    if check_usage and db is not None and client_id > 0:
        await _check_usage_limits(db, client_id)

    from fleetmule_core.integrations.s3 import get_s3_service

    pdf_bytes = await asyncio.to_thread(get_s3_service().download_file, s3_key)
    if not pdf_bytes:
        raise OverlayAiJobError(404, "PDF file not found in storage")
    if len(pdf_bytes) > MAX_AI_DETECT_PDF_BYTES:
        raise OverlayAiJobError(
            413,
            f"PDF exceeds maximum allowed size of "
            f"{MAX_AI_DETECT_PDF_BYTES // (1024 * 1024)} MB for AI detection.",
        )

    try:
        page_count = await asyncio.to_thread(count_pdf_pages, pdf_bytes)
    except Exception as exc:
        logger.warning("overlay_ai_page_count_failed", error=str(exc))
        page_count = 1
    max_pages = get_max_ai_detect_pages()
    if page_count > max_pages:
        raise OverlayAiJobError(
            413, str(OverlayAiPageLimitExceeded(page_count, max_pages))
        )

    redis = make_redis()
    try:
        active = await count_active_jobs(redis, user_id)
        if active >= MAX_ACTIVE_PER_USER:
            raise OverlayAiJobError(
                429,
                "Another field detection is already running. Wait for it to "
                "finish before starting a new one.",
            )
        carrier_active = await count_active_carrier_jobs(redis, client_id)
        if carrier_active >= MAX_ACTIVE_PER_CARRIER:
            raise OverlayAiJobError(
                429,
                "This carrier already has too many field detections running. "
                "Wait for one to finish before starting a new one.",
            )

        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id,
            "status": STATUS_QUEUED,
            "user_id": user_id,
            "client_id": client_id,
            "s3_key": s3_key,
            "fields_definition": fields_definition,
            "page_count": page_count,
            "pages": pending_pages(page_count),
            "stage": "queued",
            "message": "Starting field detection…",
            "current_page_index": None,
            "error": None,
            "result": None,
            "created_at": datetime.now(UTC).isoformat(),
            "started_at": None,
            "finished_at": None,
        }
        await save_job(redis, job)
        index_key = USER_JOBS_KEY.format(user_id=user_id)
        await redis.sadd(index_key, job_id)
        await redis.expire(index_key, USER_INDEX_TTL_SECONDS)
        carrier_key = None
        if client_id > 0:
            carrier_key = CARRIER_JOBS_KEY.format(client_id=client_id)
            await redis.sadd(carrier_key, job_id)
            await redis.expire(carrier_key, USER_INDEX_TTL_SECONDS)
        try:
            await enqueue_overlay_ai_detect(job_id, background_tasks=background_tasks)
        except Exception:
            await redis.delete(JOB_KEY.format(job_id=job_id))
            await redis.srem(index_key, job_id)
            if carrier_key is not None:
                await redis.srem(carrier_key, job_id)
            raise
        logger.info(
            "overlay_ai_job_submitted",
            job_id=job_id,
            user_id=user_id,
            client_id=client_id,
            page_count=page_count,
        )
        return job
    finally:
        await redis.aclose()


async def get_overlay_ai_job(
    *,
    job_id: str,
    user_id: int,
    client_id: int,
) -> dict[str, Any]:
    """Load a job the current user owns for this carrier (or global client_id=0)."""
    redis = make_redis()
    try:
        job = await load_job(redis, job_id)
    finally:
        await redis.aclose()
    if job is None:
        raise OverlayAiJobError(404, "Detection job was lost — please try again")
    if int(job.get("user_id") or 0) != user_id:
        raise OverlayAiJobError(404, "Detection job was lost — please try again")
    if int(job.get("client_id") or 0) != client_id:
        raise OverlayAiJobError(404, "Detection job was lost — please try again")
    return job
