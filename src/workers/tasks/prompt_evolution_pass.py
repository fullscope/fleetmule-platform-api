"""Celery task: daily prompt-evolution pass.

Analyses the last window of Molly turn telemetry, files bug-candidate
issues, and — when evidence clears its thresholds — opens a draft PR
proposing edits to the machine-curated section of the global prompt.
No-ops (with a logged reason) when the GitHub App credentials are not
configured.

Time limits are overridden: the default worker limits (300s/240s) are
sized for API-adjacent jobs, while this pass runs two LLM stages plus
GitHub round-trips.

No retries: the pass is a daily batch whose stages are individually
guarded and idempotent across days — a failed run simply leaves the work
to tomorrow rather than re-spending LLM calls today.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.prompt_evolution_pass.run_prompt_evolution_pass",
    bind=True,
    soft_time_limit=540,
    time_limit=600,
    max_retries=0,
)
def run_prompt_evolution_pass(self) -> dict:
    """Daily sweep: telemetry → bug candidates + prompt proposal draft PR."""
    from src.services.prompt_evolution.pipeline import run_daily_pass

    try:
        return run_async(run_daily_pass())
    except Exception as exc:
        logger.error("prompt_evolution_pass_failed", error=str(exc), exc_info=True)
        raise
