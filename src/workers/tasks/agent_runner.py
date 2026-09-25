"""Tier 2 — AI cron agent runner.

Runs the Molly orchestrator (``fleetmule_agents.orchestrator.build_orchestrator``,
all 7 platform sub-agents) headlessly on a schedule, using the ``agent_prompt``
configured on a ``cron_agent`` ``ScheduledTask``. This is the same engine used
by Molly web chat — no bespoke tool registry, no per-task tool selection.
"""

from datetime import UTC, datetime

import structlog

from src.workers.agent_support import (
    build_unattended_run_model,
    ensure_worker_agents_configured,
)
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.headless_run import (
    HeadlessPreflightError,
    build_headless_deps,
    close_run_while_paused,
    preflight_headless_run,
    resolve_molly_actor,
    run_headless_orchestrator,
)

# Re-exported: these were defined here before ``headless_run`` existed, and the
# event-driven runner needs the same answers. Kept importable under the old
# names because three test modules still reach for them *here* —
# ``tests/unit/test_agent_runner.py`` (``_run_agent_with_retry``,
# ``_GEMINI_MAX_RETRIES``, ``_GEMINI_BACKOFF_BASE``),
# ``tests/workers/test_agent_runner_celery.py`` (``_looks_interactive`` and the
# two constants) and ``tests/workers/test_agent_runner_preflights.py``
# (``_CORRECTIVE_MESSAGE``). Named rather than left as "nothing has to know
# where they moved", because that sentence reads like the block is unused: a
# grep for the symbols lands on their definitions in ``headless_run`` and on
# this import, and the consumers only show up if you grep for
# ``from src.workers.tasks.agent_runner import``. Dropping the block is a
# collection error in all three.
from src.workers.headless_run import (  # noqa: F401  isort:skip
    _CORRECTIVE_MESSAGE,
    _GEMINI_BACKOFF_BASE,
    _GEMINI_MAX_RETRIES,
    _looks_interactive,
    _run_agent_with_retry,
)
from src.workers.tasks.automation_runner import _ZOMBIE_THRESHOLD_SECONDS

logger = structlog.get_logger()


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
    from sqlalchemy import text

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

        # ── Molly paused for this carrier ───────────────────────────────────
        # Asked before the run is marked running, so a paused Molly spends
        # nothing, books no usage row and delivers nothing. The scheduler holds
        # her due runs while she is paused; this is one queued just before the
        # pause, or started by hand during it.
        if await close_run_while_paused(db, run, client_id=task.client_id):
            return

        run.status = RunStatus.running
        run.started_at = datetime.now(UTC)
        # A run started over starts clean. A failed attempt's finish and message
        # would otherwise stay on it, and on a success read as that failure.
        run.finished_at = None
        run.duration_ms = None
        run.error_message = None
        db.add(run)
        await db.commit()

        # Bound before the try so the usage-row write after it can never hit
        # an unbound name — a preflight failure raises before the run block
        # (re)assigns these, and that failed run still books a usage row.
        # Filled in by ``run_headless_orchestrator`` as it goes, so the usage
        # row keeps its correlation even for a run that raised.
        telemetry: dict = {}

        try:
            # ── Preflight: fleetmule_agents configured on this worker ──────
            ensure_worker_agents_configured()

            client = await db.get(Client, task.client_id)
            client_name = client.name if client else "Unknown"

            # ── Preflight: identity, membership, credit ────────────────────
            # Membership and credit are shared with the event-driven runner —
            # "may this run at all" is an authority question and two answers is
            # one too many. *Who* it runs as is not shared, and deliberately:
            # a scheduled automation runs as its author, and nobody else. The
            # event path's ``resolve_system_run_identity`` falls back to an
            # active ``carrier_owner``, which is right for a platform-seeded
            # trigger that never had an author and wrong for one whose author
            # is gone — that would hand the run access nobody granted, quietly.
            from fleetmule_core.models.user import User  # noqa: PLC0415

            creator = await db.get(User, task.created_by) if task.created_by else None
            if creator is None:
                # Worded here rather than in the preflight because only this
                # caller knows the identity it was looking for was an author.
                raise HeadlessPreflightError(
                    "This automation's creator is missing or deactivated — "
                    "re-save the automation as an active user to run it."
                )
            user = await preflight_headless_run(
                db,
                client_id=task.client_id,
                user=creator,
                charge_credits=True,
            )

            # ── Run it ──────────────────────────────────────────────────────
            # Everything about *how* an unattended run executes — the Gemini
            # backoff, the one-shot output guard, the turn note — lives in
            # ``headless_run``. What is scheduled-specific is the prefix and
            # the surface name.
            from src.settings import get_settings  # noqa: PLC0415

            # ── Who this run acts as ───────────────────────────────────────
            # Historically: the automation's *creator*. An owner who saved an
            # automation in March was lending Molly owner-level authority,
            # unattended, indefinitely. Where the carrier has enabled the
            # autonomy policy, Molly acts as herself instead and the creator
            # becomes ``requested_by_user_id`` — intent, not authority.
            #
            # ``build_headless_deps`` takes both ``user`` and ``external_user_id``
            # from it, and ``external_user_id`` is the half that actually changes
            # anything: it is what the Tier-2 REST tools send back to the API,
            # and what the bot-auth middleware turns into the JWT every
            # permission check then reads.
            acting_user = user
            requested_by_user_id: int | None = None
            molly = await resolve_molly_actor(db, task.client_id)
            if molly is not None:
                acting_user = molly
                requested_by_user_id = task.created_by

            result = await run_headless_orchestrator(
                prompt=task.agent_prompt or "Generate a report.",
                system_prompt_prefix=_build_cron_prompt_prefix(
                    client_name, task.client_id
                ),
                deps=build_headless_deps(
                    user=acting_user,
                    client_id=task.client_id,
                    db=db,
                    surface_name="cron_agent",
                    metadata={
                        "scheduled_task_id": task.id,
                        "run_id": run.id,
                        "requested_by_user_id": requested_by_user_id,
                    },
                ),
                model=build_unattended_run_model(get_settings().CRON_AGENT_MODEL),
                span_name="cron",
                client_id=task.client_id,
                log_context={"task_id": task_id, "run_id": run_id},
                # Filled in as the run proceeds, so a run that raises still has
                # its trace on the usage row below.
                telemetry=telemetry,
            )

            run.status = RunStatus.success
            run.output_text = result.output
            run.input_tokens = result.input_tokens
            run.output_tokens = result.output_tokens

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

        if task is not None:
            await _record_usage_and_deliver(
                db,
                task,
                run,
                turn_note=telemetry.get("turn_note", {}),
                turn_trace=telemetry.get("trace_id"),
            )


async def _record_usage_and_deliver(
    db, task, run, *, turn_note: dict, turn_trace: str | None
) -> None:
    """Book the run's usage row, then deliver its output — both durably.

    Usage is recorded for every run that started, success or not: a failed run
    that books no row is invisible to per-carrier failure counts, the same
    reason the chat surfaces write a zero-token row on their error paths.
    Delivery still happens only on success — the one-shot guard guarantees
    success means a clean, non-interactive report, never junk.

    ``record_usage`` commits its own row, but ``deliver_output`` only
    flushes — and the worker session's close rolls back anything
    uncommitted, so delivery needs the explicit commit below. A failed
    usage write must not take delivery down with it, and its rollback
    expires every in-session object (reading an expired attribute in an
    async context raises MissingGreenlet) — hence the re-fetch between
    the two steps.
    """
    from fleetmule_core.models.scheduled_task import (  # noqa: PLC0415
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )

    task_id, run_id = task.id, run.id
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
        await db.rollback()
        run = await db.get(ScheduledTaskRun, run_id)
        task = await db.get(ScheduledTask, task_id)
        if run is None or task is None:
            logger.error(
                "cron_agent_finalize_missing_after_rollback",
                task_id=task_id,
                run_id=run_id,
            )
            return

    if succeeded:
        try:
            from fleetmule_core.services.tasks_service import (  # noqa: PLC0415
                deliver_output,
            )

            await deliver_output(db, task, run)
            await db.commit()
        except Exception:
            logger.error(
                "cron_agent_delivery_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            await db.rollback()
