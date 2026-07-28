"""Tier 2 — AI cron agent runner.

Runs the Molly orchestrator (``fleetmule_agents.orchestrator.build_orchestrator``,
all 7 platform sub-agents) headlessly on a schedule, using the ``agent_prompt``
configured on a ``cron_agent`` ``ScheduledTask``. This is the same engine used
by Molly web chat — no bespoke tool registry, no per-task tool selection.
"""

import asyncio
from datetime import UTC, datetime

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.tasks.automation_runner import _ZOMBIE_THRESHOLD_SECONDS

logger = structlog.get_logger()


class _CronPreflightError(RuntimeError):
    """Raised when a preflight check fails or the output guard rejects a run.

    Caught by the same broad ``except Exception`` handler as any other agent
    failure — the message is written to ``run.error_message`` and the run is
    marked ``failed`` so the scheduler retries on the next interval.
    """


# ── One-shot output guard ─────────────────────────────────────────────────────
# The cron agent runs unattended — nobody is present to answer a clarifying
# question, confirm an assumption, or reply "yes". Output that looks like it's
# soliciting a human reply is useless junk and must never be delivered to a
# customer's Telegram/email.

_MIN_REPORT_LENGTH = 40

_INTERACTIVE_PHRASES = (
    "would you like",
    "let me know",
    "shall i",
    "do you want",
    "which company",
    "please confirm",
    "please clarify",
)

# Delegation sentinels emitted by fleetmule_agents when a sub-agent call could
# not be completed (see fleetmule_agents.core.delegation) — these are internal
# routing markers, not a finished report.
_DELEGATION_SENTINELS = (
    "[SUB_AGENT_NO_CLIENT",
    "[SUB_AGENT_UNAVAILABLE",
    "[SUB_AGENT_QUOTA",
)

_CORRECTIVE_MESSAGE = (
    "There is no human in this conversation and nobody can reply. Do not ask "
    "questions or offer options. Proceed with reasonable assumptions (state "
    "them) and produce the complete final report now."
)


def _looks_interactive(text: str) -> bool:
    """Heuristic: does this output look like it's waiting on a human reply?

    True when the output is empty/very short, ends with a question mark,
    contains a phrase that solicits a reply, or is mostly a delegation
    sentinel rather than a finished report.
    """
    stripped = (text or "").strip()
    if len(stripped) < _MIN_REPORT_LENGTH:
        return True
    if stripped.endswith("?"):
        return True
    lowered = stripped.lower()
    if any(phrase in lowered for phrase in _INTERACTIVE_PHRASES):
        return True
    if any(sentinel in stripped for sentinel in _DELEGATION_SENTINELS):
        return True
    return False


def _build_cron_prompt_prefix(client_name: str, client_id: int) -> str:
    """Surface-specific orchestrator prompt prefix for unattended cron runs.

    Prepended ahead of the shared fleetmule-agents common prompt (delegation
    routing, sentinel handling, etc.) inside ``build_orchestrator()``. Mirrors
    the role ``WEB_CHAT_PROMPT_PREFIX`` plays for the web chat surface.
    """
    return (
        f"UNATTENDED SCHEDULED RUN — the active company is client_id={client_id} "
        f"({client_name}). Nobody is present to answer questions, confirm "
        "actions, or reply.\n"
        "- NEVER ask a question or request clarification — there is nobody to "
        "reply. State any assumptions you make and proceed.\n"
        "- Do NOT use messaging/delivery tools (e.g. send a Telegram message, "
        "send an email) — the platform delivers your final text output "
        "through the automation's configured channels automatically.\n"
        "- Prefer read-only investigation unless the prompt below explicitly "
        "instructs you to create, update, or delete records.\n"
        "- Produce a self-contained final report, not a conversational reply. "
        "Highlight urgency with these conventions:\n"
        "    🔴 CRITICAL — already expired/overdue, needs immediate action\n"
        "    ⚠️ WARNING — due/expiring within 14 days\n"
        "    ℹ️ INFO — due/expiring within 30 days, or a noteworthy trend\n"
        "- Lead with a summary (total counts, critical items first), then "
        "details. If no issues are found, say so concisely — don't fabricate "
        "problems.\n\n"
    )


# Gemini 429 retry configuration
_GEMINI_MAX_RETRIES = 3
_GEMINI_BACKOFF_BASE = 3.0  # seconds — doubles each attempt: 3s, 6s, 12s


async def _run_agent_with_retry(agent, prompt: str, *, deps, **run_kwargs):
    """Run a pydantic-ai agent with exponential backoff on Gemini 429 errors.

    Retries up to _GEMINI_MAX_RETRIES times when Gemini responds with a
    RESOURCE_EXHAUSTED (429) error.  Each retry waits longer than the last
    (3 s, 6 s, 12 s) to spread load across Celery workers.  After all retries
    are exhausted the final exception is re-raised so the caller can decide
    how to record the failure.

    ``**run_kwargs`` is forwarded verbatim to ``agent.run()`` (e.g. ``model``,
    ``message_history``, ``usage_limits``) so this helper stays agnostic to
    which run-time overrides the caller needs.
    """
    last_exc: Exception | None = None
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return await agent.run(prompt, deps=deps, **run_kwargs)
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


def _ensure_worker_agents_configured() -> None:
    """Configure fleetmule_agents in this worker process if not already done.

    Celery workers never run the FastAPI lifespan, so fleetmule_agents is
    configured lazily here on first cron_agent execution rather than at
    ``worker_process_init`` — cadence is >=720 min, so paying the
    configuration cost once on first use is irrelevant, and workers that
    never run an AI Agent automation never pay it at all.
    """
    from src.agents_setup import (  # noqa: PLC0415
        configure_agents,
        is_agents_configured,
    )

    if is_agents_configured():
        return
    if not configure_agents():
        raise _CronPreflightError(
            "AI agents not configured on worker — check APP_CHAT_ENABLED / "
            "APP_AGENTS_CONFIG"
        )


def _build_cron_run_model(model_spec: str):
    """Build the per-run ``FallbackModel``: smart model first, chain fallback.

    ``chain`` is built fresh via ``build_chat_model_chain()`` (NOT the
    ``lru_cache``-memoised ``get_chat_model_chain()`` accessor) because this
    coroutine may run inside a freshly-created event loop per Celery task —
    reusing a cached chain built on a different (possibly closed) loop would
    strand its httpx clients.

    Falls back to the chain alone (no smart leg) if the smart model fails to
    build (missing API key, bad spec, etc.) — a degraded run beats no run.
    """
    import httpx
    from fleetmule_agents.core.config import _current_config
    from fleetmule_agents.core.model_factory import _build_single_model
    from fleetmule_core.services.chat.model_chain import build_chat_model_chain
    from fleetmule_core.services.chat.retrying_model import RetryingModel
    from fleetmule_core.settings import get_settings as get_core_settings
    from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior
    from pydantic_ai.models.fallback import FallbackModel

    chain = build_chat_model_chain()

    # Every leg the FallbackModel might fall through from must also appear in
    # RetryingModel's own retry set — keep in sync with
    # fleetmule_core.services.chat.model_chain.build_chat_model_chain().
    fallback_on = (
        ModelAPIError,
        UnexpectedModelBehavior,
        asyncio.TimeoutError,
        httpx.TimeoutException,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
    )

    try:
        core_settings = get_core_settings()
        smart = RetryingModel(
            _build_single_model(_current_config(), "orchestrator", model_spec),
            # Same retry knobs as the chain legs (see build_chat_model_chain)
            # so the smart leg isn't quietly less resilient than the fallback.
            max_attempts=core_settings.CHAT_PER_MODEL_RETRIES,
            backoff_ms=core_settings.CHAT_RETRY_BACKOFF_MS,
        )
        return FallbackModel(smart, chain, fallback_on=fallback_on)
    except Exception:
        logger.warning(
            "cron_agent_smart_model_build_failed",
            model_spec=model_spec,
            exc_info=True,
        )
        return chain


@app.task(
    name="src.workers.tasks.agent_runner.execute_cron_agent",
    # Molly orchestrator runs (7 sub-agents, multi-delegation reports) need
    # much more headroom than the old bespoke-tool-registry agent. 1500s/1800s
    # mirrors the automation_runner document_ai_backfill precedent.
    soft_time_limit=1500,
    time_limit=1800,
    # Same retry policy as execute_automation: no autoretry on generic exceptions.
    # A retry with the same run_id would hit the idempotency guard (status=running)
    # and be silently skipped, leaving the run stuck at 'running' forever.
    # Failures are written to the run record; the scheduler creates a fresh run
    # on the next poll interval.  Hard SIGKILL is handled by the zombie-reaper
    # beat task (reap_zombie_runs) in automation_runner.py — agent runs share the
    # same scheduled_task_runs table and are reaped by the same job.
    dont_autoretry_for=(Exception,),
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
)
def execute_cron_agent(task_id: int, run_id: int):
    """Execute an AI-powered cron agent (Molly orchestrator, headless)."""
    run_async(_execute_cron_agent_async(task_id, run_id))


async def _execute_cron_agent_async(task_id: int, run_id: int):
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from fleetmule_core.models.user import User
    from fleetmule_core.models.user_carrier_role import UserCarrierRole
    from sqlalchemy import text
    from sqlmodel import select

    async with get_async_db() as db:
        task = await db.get(ScheduledTask, task_id)

        if not task:
            logger.error("cron_agent_missing_records", task_id=task_id, run_id=run_id)
            return

        # Idempotency guard — use SELECT FOR UPDATE SKIP LOCKED to prevent
        # a redelivered Celery task from re-executing an already-running or
        # completed run (e.g. after SIGTERM on a rolling deploy).
        # IMPORTANT: the real Postgres table is "scheduled_task_runs" (plural,
        # snake_case).  The original code used "scheduledtaskrun" which caused
        # UndefinedTableError on every Postgres call, triggering a rollback that
        # expired all ORM objects and ultimately left every run stuck at "running".
        try:
            row = await db.execute(
                text(
                    "SELECT status FROM scheduled_task_runs "
                    "WHERE id = :run_id FOR UPDATE SKIP LOCKED"
                ),
                {"run_id": run_id},
            )
            result_row = row.fetchone()
        except Exception:
            # SQLite (tests) doesn't support FOR UPDATE SKIP LOCKED — fall back
            # to a plain read so tests still exercise the rest of the function.
            # Roll back any aborted transaction first so subsequent queries
            # don't raise InFailedSQLTransactionError on asyncpg.
            await db.rollback()
            run_obj = await db.get(ScheduledTaskRun, run_id)
            # Re-fetch task because rollback() expires all in-session objects.
            task = await db.get(ScheduledTask, task_id)
            if task is None:
                logger.error(
                    "cron_agent_missing_records", task_id=task_id, run_id=run_id
                )
                return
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

        if current_status == RunStatus.success:
            # Already completed successfully — skip.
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

        if current_status == RunStatus.running:
            # Could be a live worker or a zombie left by a killed ECS task.
            # Reclaim the run if it has been stuck longer than the hard time limit.
            started_at = run.started_at
            elapsed = (
                (
                    datetime.now(UTC)
                    - (
                        started_at.replace(tzinfo=UTC)
                        if started_at.tzinfo is None
                        else started_at
                    )
                ).total_seconds()
                if started_at
                else _ZOMBIE_THRESHOLD_SECONDS + 1
            )
            if elapsed < _ZOMBIE_THRESHOLD_SECONDS:
                logger.info(
                    "cron_agent_run_locked_active",
                    task_id=task_id,
                    run_id=run_id,
                    elapsed_s=int(elapsed),
                )
                return
            logger.warning(
                "cron_agent_run_zombie_reclaimed",
                task_id=task_id,
                run_id=run_id,
                elapsed_s=int(elapsed),
            )
            run.status = RunStatus.failed
            run.finished_at = datetime.now(UTC)
            run.error_message = (
                f"Auto-reclaimed: worker was killed after {int(elapsed)}s "
                "(ECS task replaced or OOM). Re-executing now."
            )
            db.add(run)
            await db.commit()
            # Fall through to re-execute below

        if current_status == RunStatus.failed:
            logger.info(
                "cron_agent_run_retrying",
                task_id=task_id,
                run_id=run_id,
            )

        run.status = RunStatus.running
        run.started_at = datetime.now(UTC)
        db.add(run)
        await db.commit()

        try:
            # ── Preflight: fleetmule_agents configured on this worker ──────
            _ensure_worker_agents_configured()

            client = await db.get(Client, task.client_id)
            client_name = client.name if client else "Unknown"

            # ── Preflight: run identity (task.created_by) ──────────────────
            user = await db.get(User, task.created_by) if task.created_by else None
            if user is None or not user.is_active:
                raise _CronPreflightError(
                    "This automation's creator is missing or deactivated — "
                    "re-save the automation as an active user to run it."
                )
            membership_result = await db.execute(
                select(UserCarrierRole).where(
                    UserCarrierRole.user_id == user.id,
                    UserCarrierRole.carrier_id == task.client_id,
                )
            )
            if membership_result.first() is None:
                raise _CronPreflightError(
                    "This automation's creator no longer has access to this "
                    "carrier — re-save the automation as an active member of "
                    "this carrier."
                )

            # ── Preflight: monthly AI agent credit limit ───────────────────
            from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
                CATEGORY_MOLLY_AGENT,
            )
            from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
                check_credit_limit,
            )

            allowed, _used, _limit = await check_credit_limit(
                db, task.client_id, CATEGORY_MOLLY_AGENT
            )
            if not allowed:
                raise _CronPreflightError(
                    "Monthly AI agent credit limit reached for this carrier — "
                    "contact your administrator or wait for next month's reset."
                )

            # ── Build the orchestrator + model chain for this run ──────────
            from fleetmule_agents.core.deps import PlatformDeps  # noqa: PLC0415
            from fleetmule_agents.core.limits import (  # noqa: PLC0415
                default_usage_limits,
            )
            from fleetmule_agents.orchestrator import (  # noqa: PLC0415
                build_orchestrator,
            )

            from src.settings import get_settings  # noqa: PLC0415

            settings = get_settings()

            prefix = _build_cron_prompt_prefix(client_name, task.client_id)
            orchestrator, _sub_agents = build_orchestrator(
                user_id=None,
                surface_tools=None,
                system_prompt_prefix=prefix,
                surface="web",
            )
            run_model = _build_cron_run_model(settings.CRON_AGENT_MODEL)

            # api_base_url/bot_api_key feed the Tier-2 auto-generated REST
            # tools (real HTTP back to the API). Source the URL from the
            # agents config (APP_AGENTS_CONFIG honours container networking;
            # localhost would be wrong in a separate worker container) and
            # authenticate with the bot API key like the tgbot surface does.
            # The preflight guarantees configure() ran, so _current_config()
            # only raises in unit tests that stub the preflight — fall back
            # to localhost there.
            from fleetmule_agents.core.config import _current_config

            try:
                api_base_url = _current_config().api_base_url
            except Exception:
                api_base_url = f"http://localhost:{settings.API_PORT or 8000}"

            deps = PlatformDeps(
                external_user_id=str(user.id),
                api_base_url=api_base_url,
                bot_api_key=settings.BOT_API_KEY.get_secret_value(),
                client_id=task.client_id,
                progress_callback=None,
                metadata={
                    "surface": "cron_agent",
                    "scheduled_task_id": task.id,
                    "run_id": run.id,
                },
                db=db,
                user=user,
                system_role=getattr(user, "role", None),
                surface="web",
            )

            from fleetmule_agents.core.turn_note import (  # noqa: PLC0415
                build_turn_note,
                current_trace_id,
                molly_turn_span,
            )

            # Bound before the run so the usage-row write far below can never
            # hit an unbound name if this path is ever restructured.
            turn_note: dict = {}
            turn_trace: str | None = None

            # ── Run the agent ───────────────────────────────────────────────
            # Built inside the span so the note carries the run's trace id;
            # the usage row is written further below, outside it.
            # all_messages() is right here (unlike the chat surfaces): this
            # run starts with an empty history, and the corrective turn below
            # receives the first run's messages as its history — so the final
            # result's full message list is exactly this task's own work.
            with molly_turn_span("cron", client_id=task.client_id):
                # Read first: if the run raises, this is the only correlation
                # the failure row further below will have.
                turn_trace = current_trace_id()
                result = await _run_agent_with_retry(
                    orchestrator,
                    task.agent_prompt or "Generate a report.",
                    deps=deps,
                    model=run_model,
                    message_history=[],
                    usage_limits=default_usage_limits(),
                )
                turn_note = build_turn_note(result.all_messages())

            total_input_tokens = 0
            total_output_tokens = 0
            usage = result.usage()
            total_input_tokens += usage.input_tokens or 0
            total_output_tokens += usage.output_tokens or 0

            # ── One-shot output guard ────────────────────────────────────────
            # The run is unattended — no user can reply, so interactive output
            # (a question, a request for confirmation, an empty/junk response)
            # is useless. Give the agent exactly one corrective turn to produce
            # a real report before giving up.
            if _looks_interactive(result.output or ""):
                logger.warning(
                    "cron_agent_corrective_turn",
                    task_id=task_id,
                    run_id=run_id,
                )
                with molly_turn_span("cron", client_id=task.client_id):
                    result = await _run_agent_with_retry(
                        orchestrator,
                        _CORRECTIVE_MESSAGE,
                        deps=deps,
                        model=run_model,
                        message_history=result.all_messages(),
                        usage_limits=default_usage_limits(),
                    )
                    turn_note = build_turn_note(result.all_messages())
                usage = result.usage()
                total_input_tokens += usage.input_tokens or 0
                total_output_tokens += usage.output_tokens or 0

                if _looks_interactive(result.output or ""):
                    # Deliver-only-clean gate: a failed run (retried next
                    # interval) beats sending junk to a customer's channel.
                    raise _CronPreflightError(
                        "Agent did not produce a final report after a "
                        "corrective turn — the output still looked "
                        "interactive/empty. This run will be retried on the "
                        "next scheduled interval."
                    )

            # Record success
            run.status = RunStatus.success
            run.output_text = result.output
            run.input_tokens = total_input_tokens
            run.output_tokens = total_output_tokens

        except Exception as exc:
            logger.error(
                "cron_agent_error", task_id=task_id, run_id=run_id, exc_info=True
            )
            # Roll back any partial DB writes from the failed agent before
            # writing the failure status — asyncpg leaves the session in a
            # broken state after any error and raises InFailedSQLTransactionError
            # on every subsequent query until an explicit ROLLBACK.
            error_message = str(exc)
            await db.rollback()
            # Re-fetch run and task after rollback: rollback() expires ALL
            # in-session objects regardless of expire_on_commit.  Reading an
            # expired attribute in an async context raises MissingGreenlet.
            run = await db.get(ScheduledTaskRun, run_id)
            task = await db.get(ScheduledTask, task_id)
            if run is None:
                logger.error(
                    "cron_agent_run_missing_after_rollback",
                    task_id=task_id,
                    run_id=run_id,
                )
                return
            run.status = RunStatus.failed
            run.error_message = error_message

        run.finished_at = datetime.now(UTC)
        started = run.started_at  # read once — safe on the freshly-fetched object
        if started:
            started_aware = (
                started.replace(tzinfo=UTC) if started.tzinfo is None else started
            )
            run.duration_ms = int(
                (run.finished_at - started_aware).total_seconds() * 1000
            )

        try:
            db.add(run)
            await db.commit()

            # Update task stats (task may be None if re-fetch failed)
            if task is not None:
                task.last_run_at = started
                task.run_count = (task.run_count or 0) + 1
                db.add(task)
                await db.commit()
        except Exception:
            logger.error(
                "cron_agent_commit_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            await db.rollback()
            raise

        # Record usage for every finished run, success or not: a failed run
        # that books no row is invisible to per-carrier failure counts, the
        # same reason the chat surfaces write a zero-token row on their error
        # paths. Output delivery below still happens only on success — the
        # one-shot guard guarantees success means a clean, non-interactive
        # report, never junk.
        if task is not None:
            succeeded = run.status == RunStatus.success
            try:
                from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
                    CATEGORY_MOLLY_AGENT,
                )
                from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
                    record_usage,
                )

                from src.settings import get_settings  # noqa: PLC0415

                usage_metadata: dict = {
                    "scheduled_task_id": task.id,
                    "run_id": run.id,
                    **turn_note,
                }
                if not succeeded:
                    usage_metadata["error"] = "run_failed"
                    # turn_note is empty when the very first run raised, so
                    # fall back to the trace captured at span entry.
                    if turn_trace is not None:
                        usage_metadata.setdefault("trace", turn_trace)

                await record_usage(
                    db=db,
                    carrier_id=task.client_id,
                    user_id=task.created_by,
                    category=CATEGORY_MOLLY_AGENT,
                    source="cron_agent",
                    input_tokens=run.input_tokens or 0 if succeeded else 0,
                    output_tokens=run.output_tokens or 0 if succeeded else 0,
                    model_spec=get_settings().CRON_AGENT_MODEL if succeeded else None,
                    metadata=usage_metadata,
                )
            except Exception:
                logger.warning(
                    "cron_agent_usage_record_failed",
                    task_id=task_id,
                    run_id=run_id,
                    exc_info=True,
                )

            if succeeded:
                try:
                    from fleetmule_core.services.tasks_service import (  # noqa: PLC0415
                        deliver_output,
                    )

                    await deliver_output(db, task, run)
                except Exception:
                    logger.error(
                        "cron_agent_delivery_error",
                        task_id=task_id,
                        run_id=run_id,
                        exc_info=True,
                    )
