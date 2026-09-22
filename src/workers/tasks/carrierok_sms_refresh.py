"""Celery task: refresh one DOT from CarrierOK ``GET /v2/profile``.

Invoked lazily when compliance views a carrier whose snapshot is missing or
older than ``APP_CARRIEROK__REFRESH_AFTER_HOURS``. Never a fleet sweep.
"""

from __future__ import annotations

import structlog
from fleetmule_core.integrations.carrierok import CarrierOkError, fetch_profile
from fleetmule_core.services.carrierok_sms_service.cache import (
    clear_fetch_started,
    get_snapshot_record,
    is_carrierok_enabled,
    mark_fetch_started,
    snapshot_is_fresh,
    store_negative_result,
    store_snapshot,
)

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.carrierok_sms_refresh.refresh_carrierok_sms",
    bind=True,
    max_retries=4,
    default_retry_delay=30,
    autoretry_for=(CarrierOkError,),
    retry_backoff=True,
    retry_backoff_max=120,
    retry_jitter=True,
)
def refresh_carrierok_sms(self, dot_number: str) -> dict:
    try:
        return run_async(_refresh(dot_number))
    except CarrierOkError as exc:
        if exc.status_code == 402:
            logger.error(
                "carrierok_sms_refresh_billing",
                dot=dot_number,
                error=str(exc),
            )
            return {"ok": False, "dot": dot_number, "reason": "billing"}
        logger.warning(
            "carrierok_sms_refresh_failed",
            dot=dot_number,
            status_code=exc.status_code,
            error=str(exc),
        )
        raise


async def _refresh(dot_number: str) -> dict:
    dot = (dot_number or "").strip()
    if not dot:
        return {"ok": False, "reason": "empty_dot"}
    if not is_carrierok_enabled():
        return {"ok": False, "dot": dot, "reason": "disabled"}

    async with get_async_db() as db:
        record = await get_snapshot_record(db, dot)
        if snapshot_is_fresh(record):
            return {"ok": True, "dot": dot, "skipped": True, "reason": "fresh"}

        await mark_fetch_started(db, dot)
        try:
            fetched = await fetch_profile(dot)
            if fetched is None:
                await store_negative_result(db, dot)
                return {"ok": False, "dot": dot, "reason": "not_found"}
            await store_snapshot(
                db,
                dot_number=dot,
                raw_item=fetched.raw_item,
                snapshot=fetched.snapshot,
            )
            return {
                "ok": True,
                "dot": dot,
                "snapshot_date": fetched.snapshot.snapshot_date,
            }
        except CarrierOkError as exc:
            if exc.status_code == 402:
                await store_negative_result(db, dot)
                logger.error(
                    "carrierok_sms_refresh_billing",
                    dot=dot,
                    error=str(exc),
                )
                return {"ok": False, "dot": dot, "reason": "billing"}
            await clear_fetch_started(db, dot)
            raise
        except Exception:
            await clear_fetch_started(db, dot)
            raise
