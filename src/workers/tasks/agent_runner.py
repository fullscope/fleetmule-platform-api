"""Tier 2 — AI cron agent runner."""

import asyncio
from datetime import UTC, datetime

import structlog

from src.db.models.scheduled_task import ScheduledTaskType  # noqa: F401
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

# Gemini 429 retry configuration
_GEMINI_MAX_RETRIES = 3
_GEMINI_BACKOFF_BASE = 3.0  # seconds — doubles each attempt: 3s, 6s, 12s


async def _run_agent_with_retry(agent, prompt: str, *, deps):
    """Run a pydantic-ai agent with exponential backoff on Gemini 429 errors.

    Retries up to _GEMINI_MAX_RETRIES times when Gemini responds with a
    RESOURCE_EXHAUSTED (429) error.  Each retry waits longer than the last
    (3 s, 6 s, 12 s) to spread load across Celery workers.  After all retries
    are exhausted the final exception is re-raised so the caller can decide
    how to record the failure.
    """
    last_exc: Exception | None = None
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return await agent.run(prompt, deps=deps)
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            is_rate_limit = "429" in exc_str and "RESOURCE_EXHAUSTED" in exc_str
            is_last_attempt = attempt >= _GEMINI_MAX_RETRIES - 1

            if is_rate_limit and not is_last_attempt:
                delay = _GEMINI_BACKOFF_BASE * (2**attempt)
                logger.warning(
                    "gemini_rate_limited_retrying",
                    attempt=attempt + 1,
                    max_retries=_GEMINI_MAX_RETRIES,
                    delay_seconds=delay,
                )
                await asyncio.sleep(delay)
                continue

            # Non-429 error or final attempt — propagate immediately
            raise

    # Should never reach here, but satisfy the type checker
    raise last_exc  # type: ignore[misc]


@app.task(
    name="src.workers.tasks.agent_runner.execute_cron_agent",
    soft_time_limit=240,
    time_limit=300,
)
def execute_cron_agent(task_id: int, run_id: int):
    """Execute an AI-powered cron agent."""
    run_async(_execute_cron_agent_async(task_id, run_id))


async def _execute_cron_agent_async(task_id: int, run_id: int):
    from pydantic_ai import Agent

    # Import tools module to trigger @register_tool decorators
    import src.services.agents.cron_agent.tools  # noqa: F401
    from src.db.models.client import Client
    from src.db.models.scheduled_task import RunStatus, ScheduledTask, ScheduledTaskRun
    from src.services.agents.cron_agent.deps import CronAgentDeps
    from src.services.agents.cron_agent.tool_registry import get_tools_by_names

    async with get_async_db() as db:
        task = await db.get(ScheduledTask, task_id)
        run = await db.get(ScheduledTaskRun, run_id)

        if not task or not run:
            logger.error("cron_agent_missing_records", task_id=task_id, run_id=run_id)
            return

        run.status = RunStatus.running
        run.started_at = datetime.now(UTC)
        db.add(run)
        await db.commit()

        try:
            # Get client info
            client = await db.get(Client, task.client_id)
            client_name = client.name if client else "Unknown"

            # Resolve tools from registry
            tool_fns = get_tools_by_names(task.agent_tools or [])

            # Build deps
            deps = CronAgentDeps(
                db=db,
                client_id=task.client_id,
                client_name=client_name,
                telegram_chat_ids=task.telegram_chat_ids,
                email_recipients=task.email_recipients,
            )

            # Create pydantic_ai agent
            agent = Agent(
                "google-gla:gemini-2.5-flash",
                deps_type=CronAgentDeps,
                output_type=str,
                tools=tool_fns,
                system_prompt=(
                    f"You are a fleet management reporting assistant for {client_name}. "
                    "Your job is to analyze fleet data and generate clear, actionable reports. "
                    "You CANNOT modify any records — only read data and generate reports. "
                    "Use the available tools to gather data, then provide a well-formatted summary. "
                    "If you need to deliver results, use the output tools (send_telegram_message, "
                    "create_notification, or send_email_report)."
                ),
            )

            # Run the agent with retry/backoff on Gemini 429 rate-limit errors
            result = await _run_agent_with_retry(
                agent,
                task.agent_prompt or "Generate a report.",
                deps=deps,
            )

            # Record success
            run.status = RunStatus.success
            run.output_text = result.output

            # Track token usage
            if hasattr(result, "usage") and result.usage:
                usage = result.usage()
                run.input_tokens = usage.input_tokens
                run.output_tokens = usage.output_tokens

        except Exception as exc:
            logger.error(
                "cron_agent_error", task_id=task_id, run_id=run_id, exc_info=True
            )
            run.status = RunStatus.failed
            run.error_message = str(exc)

        run.finished_at = datetime.now(UTC)
        if run.started_at:
            run.duration_ms = int(
                (run.finished_at - run.started_at).total_seconds() * 1000
            )

        db.add(run)
        await db.commit()

        # Update task stats
        task.last_run_at = run.started_at
        task.run_count = (task.run_count or 0) + 1
        db.add(task)
        await db.commit()

        # Deliver output if successful (for channels not handled by agent tools)
        if run.status == RunStatus.success:
            try:
                from src.services.scheduled_task_delivery import deliver_output

                await deliver_output(
                    db, task, run, skip_channels=deps.agent_delivered_channels
                )
            except Exception:
                logger.error(
                    "cron_agent_delivery_error",
                    task_id=task_id,
                    run_id=run_id,
                    exc_info=True,
                )
