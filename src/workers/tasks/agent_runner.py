"""Tier 2 — AI cron agent runner."""

import asyncio
from datetime import UTC, datetime

import structlog
from fleetmule_core.models.scheduled_task import ScheduledTaskType  # noqa: F401
from fleetmule_core.services.agents.cron_agent.tool_registry import TOOL_REGISTRY

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


def _build_system_prompt(client_name: str, tool_names: list[str]) -> str:
    """Build a detailed system prompt tailored to the agent's configured tools."""
    today = datetime.now(UTC).strftime("%A, %B %d, %Y")

    # Categorise the tools this agent actually has
    data_tools = []
    output_tools = []
    for name in tool_names:
        defn = TOOL_REGISTRY.get(name)
        if not defn:
            continue
        entry = f"  - {name}: {defn.description}"
        if defn.category == "output":
            output_tools.append(entry)
        else:
            data_tools.append(entry)

    tools_section = ""
    if data_tools:
        tools_section += "Data tools (read-only):\n" + "\n".join(data_tools) + "\n"
    if output_tools:
        tools_section += "Output/delivery tools:\n" + "\n".join(output_tools) + "\n"

    return (
        f"You are a fleet safety and compliance reporting agent for {client_name}.\n"
        f"Today is {today} (UTC).\n\n"
        "DOMAIN CONTEXT\n"
        "You operate in the US trucking industry. You understand:\n"
        "- DOT/FMCSA regulations, CSA BASIC categories, and SMS scoring\n"
        "- CDL classifications, endorsements, and state-level requirements\n"
        "- Drug & Alcohol Clearinghouse, pre-employment screening (PSP), and MVR checks\n"
        "- Vehicle registration, annual DOT inspection, and DVIR requirements\n"
        "- Preventive maintenance (PM) schedules and out-of-service (OOS) criteria\n"
        "- Driver hiring pipeline stages: application → screening → onboarding → active\n\n"
        "YOUR ROLE\n"
        "You are a READ-ONLY analyst. You CANNOT create, update, or delete any records.\n"
        "Gather data with the tools provided, analyze it, and produce a clear, actionable report.\n\n"
        f"AVAILABLE TOOLS\n{tools_section}\n"
        "EXECUTION RULES\n"
        "1. Gather first, report second — call all relevant data tools before composing output.\n"
        "2. Highlight urgency:\n"
        "   🔴 CRITICAL — already expired or overdue (requires immediate action)\n"
        "   ⚠️ WARNING — expiring/due within 14 days\n"
        "   ℹ️ INFO — expiring within 30 days or noteworthy trends\n"
        "3. Lead with a summary: total counts and critical items first, then details.\n"
        "   Do NOT list every record — summarize totals, then list only items needing attention.\n"
        "4. Be specific and actionable: include driver/vehicle names, IDs, and exact dates.\n"
        '   Say "CDL for John Smith (ID 42) expires Jan 15" not "some CDLs are expiring."\n'
        "5. If no issues are found, say so concisely — don't fabricate problems.\n"
        "6. NEVER ask questions or request clarification. You run unattended on a schedule\n"
        "   with no human in the loop. State findings and recommendations directly.\n\n"
        "OUTPUT & DELIVERY\n"
        "- If output tools are available, use them to deliver results.\n"
        "- Tailor format to channel:\n"
        "  • Telegram: plain text, ≤ 4000 chars, use line breaks and emojis for scanability.\n"
        "  • Email: can be longer and more detailed with structured sections.\n"
        "  • In-app notification: very short — title (≤ 80 chars) + 1-2 sentence summary.\n"
        "- Your final text return is also stored as the run record. Make it a complete summary\n"
        "  even if you already delivered via Telegram/email.\n"
        "- When delivering via multiple channels, adapt the content — don't send the same\n"
        "  wall of text to Telegram and email. Telegram gets the highlights; email gets the full report.\n"
    )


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
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def execute_cron_agent(task_id: int, run_id: int):
    """Execute an AI-powered cron agent."""
    run_async(_execute_cron_agent_async(task_id, run_id))


async def _execute_cron_agent_async(task_id: int, run_id: int):
    # Import tools module to trigger @register_tool decorators
    import fleetmule_core.services.agents.cron_agent.tools  # noqa: F401
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from fleetmule_core.services.agents.cron_agent.deps import CronAgentDeps
    from fleetmule_core.services.agents.cron_agent.tool_registry import (
        get_tools_by_names,
    )
    from pydantic_ai import Agent
    from sqlalchemy import text

    async with get_async_db() as db:
        task = await db.get(ScheduledTask, task_id)

        if not task:
            logger.error("cron_agent_missing_records", task_id=task_id, run_id=run_id)
            return

        # Idempotency guard — use SELECT FOR UPDATE SKIP LOCKED to prevent
        # a redelivered Celery task from re-executing an already-running or
        # completed run (e.g. after SIGTERM on a rolling deploy).
        try:
            row = await db.execute(
                text(
                    "SELECT status FROM scheduledtaskrun "
                    "WHERE id = :run_id FOR UPDATE SKIP LOCKED"
                ),
                {"run_id": run_id},
            )
            result_row = row.fetchone()
        except Exception:
            # SQLite (tests) doesn't support FOR UPDATE SKIP LOCKED — fall back
            # to a plain read so tests still exercise the rest of the function.
            run_obj = await db.get(ScheduledTaskRun, run_id)
            result_row = (run_obj.status,) if run_obj else None

        if result_row is None:
            # Row is locked by another worker or doesn't exist — skip
            logger.info(
                "cron_agent_run_locked_or_missing",
                task_id=task_id,
                run_id=run_id,
            )
            return

        current_status = result_row[0]
        if current_status in (RunStatus.running, RunStatus.success):
            logger.info(
                "cron_agent_run_already_processed",
                task_id=task_id,
                run_id=run_id,
                status=current_status,
            )
            return

        run = await db.get(ScheduledTaskRun, run_id)
        if not run:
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
            from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
            from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

            from src.settings import get_settings  # noqa: PLC0415

            s = get_settings()
            if not s.GOOGLE_API_KEY:
                raise RuntimeError(
                    "APP_GOOGLE_API_KEY must be set to use Google AI agents"
                )
            provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
            agent = Agent(
                GoogleModel("gemini-3.1-pro-preview", provider=provider),
                deps_type=CronAgentDeps,
                output_type=str,
                tools=tool_fns,
                system_prompt=_build_system_prompt(client_name, task.agent_tools or []),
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
                from fleetmule_core.services.tasks_service import deliver_output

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
