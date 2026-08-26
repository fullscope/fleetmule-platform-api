"""Celery task: AI overlay field detection for eSign PDF templates.

Production/staging enqueue this so a long Claude vision run does not occupy
an API worker. Dev/test run the same ``run_overlay_ai_detect_job`` inline
via FastAPI BackgroundTasks (see ``overlay_ai_jobs.enqueue_overlay_ai_detect``).
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# 50 pages at 2/batch: healthy runs ~15 min; a hung batch is cut at 90s and
# remaining pages are skipped rather than killing the job. Stay under the 1h
# Redis unacked-message redelivery window used by background_agent.
_SOFT_TIME_LIMIT_SECONDS = 2460  # 41 min
_HARD_TIME_LIMIT_SECONDS = 2640  # 44 min


@app.task(
    name="src.workers.tasks.overlay_ai_detect.run_overlay_ai_detect",
    soft_time_limit=_SOFT_TIME_LIMIT_SECONDS,
    time_limit=_HARD_TIME_LIMIT_SECONDS,
    dont_autoretry_for=(Exception,),
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
)
def run_overlay_ai_detect(job_id: str) -> None:
    """Run a queued overlay AI detection job."""
    from src.services.overlay_ai_jobs import run_overlay_ai_detect_job

    logger.info("overlay_ai_celery_start", job_id=job_id)
    run_async(run_overlay_ai_detect_job(job_id))
