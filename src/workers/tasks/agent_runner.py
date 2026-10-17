"""Tier 2 — AI cron agent runner.

Runs the Molly orchestrator headlessly on a schedule, using the ``agent_prompt``
configured on a ``cron_agent`` ``ScheduledTask``. This is the same engine as
Molly web chat — no bespoke tool registry, no per-task tool selection — and the
run itself is one ``Molly.run_unattended`` call (CS-20, ``unattended_run``); what
stays here is the run row, the idempotency and zombie reclaim around it, and the
delivery of the output.
"""

from datetime import UTC, datetime

import structlog
from fleetmule_agents import Done, NeedsHuman, Proposed, UnattendedRequest
from fleetmule_agents.unattended import kind_of

from src.services.personal_schedule_service import (
    INCOMPLETE_MARKER,
    PERSONAL_RUN_METADATA_KEY,
    PERSONAL_SCOPE,
    build_personal_instructions,
    reminder_text,
)
from src.workers.agent_support import ensure_worker_agents_configured
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.headless_outcome import open_question_task
from src.workers.headless_run import (
    HeadlessPreflightError,
    build_headless_deps,
    close_run_while_paused,
    preflight_headless_run,
    preflight_personal_run,
    resolve_molly_actor,
    user_carrier_summaries,
)
from src.workers.tasks.automation_runner import _ZOMBIE_THRESHOLD_SECONDS
from src.workers.unattended_run import (
    BILLED_USER_KEY,
    RUN_BUDGET_SECONDS,
    UnattendedRunFailed,
    failure_message,
    get_unattended_molly,
)

logger = structlog.get_logger()


def _build_cron_prompt_prefix(client_name: str, client_id: int) -> str:
    """Surface-specific orchestrator prompt prefix for unattended cron runs.

    Passed as the run's ``instructions``, added after the orchestrator's shared
    prompt (delegation routing, sentinel handling, etc.). Mirrors the role
    ``WEB_CHAT_PROMPT_PREFIX`` plays for the web chat surface.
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


async def _run_personal(db, task, run) -> None:
    """Run a personal schedule: the owner's own Molly turn, with no carrier.

    Same ``run_unattended`` path as a carrier automation, with three
    differences: the run acts as the owner (never Molly's service user, which
    holds a role per carrier), has no active carrier (it reaches the owner's
    companies the way a web chat that started without one does), and bills the
    owner with carrier NULL. The personal rules go in as ``instructions``; a
    ``NeedsHuman`` is just the message, with no board task opened.

    Sets the outcome on *run*; the caller commits and delivers.
    """
    from fleetmule_core.models.scheduled_task import RunStatus  # noqa: PLC0415
    from fleetmule_core.models.user import User  # noqa: PLC0415

    owner = await preflight_personal_run(
        db, user=await db.get(User, task.created_by) if task.created_by else None
    )

    # "Remind me to X": the user wrote the text, so deliver it. No model call.
    text = reminder_text(task.agent_prompt, task.schedule_type)
    if text is not None:
        run.status = RunStatus.success
        run.output_text = text
        run.output_data = {**(run.output_data or {}), "outcome": "reminder"}
        run.input_tokens = 0
        run.output_tokens = 0
        return

    ensure_worker_agents_configured()
    carriers = await user_carrier_summaries(db, owner.id)
    full_name = " ".join(
        part for part in (owner.first_name, owner.last_name) if part
    ).strip()
    end = await get_unattended_molly("cron_agent").run_unattended(
        UnattendedRequest(
            task=task.agent_prompt or "Generate a report.",
            instructions=build_personal_instructions(
                user_name=full_name or owner.email,
                user_id=owner.id,
                timezone=task.timezone,
                carriers=[(cid, name) for cid, name, _roles in carriers],
            ),
            deps=build_headless_deps(
                user=owner,
                client_id=None,
                db=db,
                surface_name="cron_agent",
                metadata={
                    "scheduled_task_id": task.id,
                    "run_id": run.id,
                    "requested_by_user_id": owner.id,
                    # Tells fleetmule-agents this is a personal run: nothing is
                    # proposed for approval and critical actions are refused.
                    PERSONAL_RUN_METADATA_KEY: True,
                },
                available_carriers=carriers,
            ),
            budget_seconds=RUN_BUDGET_SECONDS,
            usage_metadata={
                "scheduled_task_id": task.id,
                "run_id": run.id,
                "scope": PERSONAL_SCOPE,
                BILLED_USER_KEY: owner.id,
            },
            conversation_key=f"run:{run.id}",
        )
    )
    if not isinstance(end, Done):
        raise UnattendedRunFailed(failure_message(end))
    outcome = end.output
    kind = kind_of(outcome)
    logger.info(
        "personal_run_outcome",
        outcome=kind,
        stopped_at_budget=end.stopped_at_budget,
        task_id=task.id,
        run_id=run.id,
    )
    output_data = {**(run.output_data or {}), "outcome": kind}
    if end.stopped_at_budget:
        output_data["stopped_at_budget"] = True
    text = end.reply
    if isinstance(outcome, Proposed):
        # No approvals in a personal run. If the agents package still produced
        # cards, the work they stand for is not done: say so in the report.
        output_data["action_ids"] = outcome.action_ids
        output_data["held"] = list(outcome.held)
        text = (
            f"{INCOMPLETE_MARKER}: some actions needed approval, which a personal "
            "schedule cannot ask for, so they were not done."
            "\n\n"
        ) + (text or "")
    # NeedsHuman needs nothing more: its question is the message, delivered to
    # the owner like any report. No carrier board task is opened for it.
    run.status = RunStatus.success
    run.output_text = text
    run.output_data = output_data
    run.input_tokens = end.usage.input_tokens or 0
    run.output_tokens = end.usage.output_tokens or 0


@app.task(
    name="src.workers.tasks.agent_runner.execute_cron_agent",
    # Molly orchestrator runs (multi-delegation reports) need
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
        personal = getattr(task, "scope", None) == PERSONAL_SCOPE
        # A personal schedule has no carrier, so no carrier pause applies to it.
        if not personal and await close_run_while_paused(
            db, run, client_id=task.client_id
        ):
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

        try:
            if personal:
                await _run_personal(db, task, run)
            else:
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

                creator = (
                    await db.get(User, task.created_by) if task.created_by else None
                )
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

                # ── Run it: one Molly call ──────────────────────────────────────
                # The usage row is the turn's own (``UnattendedUsageSink``), booked
                # to the automation's author whoever the run acted as.
                end = await get_unattended_molly("cron_agent").run_unattended(
                    UnattendedRequest(
                        task=task.agent_prompt or "Generate a report.",
                        instructions=_build_cron_prompt_prefix(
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
                        budget_seconds=RUN_BUDGET_SECONDS,
                        usage_metadata={
                            "scheduled_task_id": task.id,
                            "run_id": run.id,
                            BILLED_USER_KEY: task.created_by,
                        },
                        conversation_key=f"run:{run.id}",
                    )
                )
                if not isinstance(end, Done):  # a ``Failed``: no outcome to record
                    raise UnattendedRunFailed(failure_message(end))
                outcome = end.output
                kind = kind_of(outcome)
                logger.info(
                    "headless_run_outcome",
                    outcome=kind,
                    stopped_at_budget=end.stopped_at_budget,
                    task_id=task_id,
                    run_id=run_id,
                )

                output_data = {**(run.output_data or {}), "outcome": kind}
                if end.stopped_at_budget:
                    # Delivered as a partial report (marked in its text); flagged
                    # here so the automations UI and reports can tell it apart.
                    output_data["stopped_at_budget"] = True
                if isinstance(outcome, NeedsHuman):
                    # The question is delivered like any report, and is also owned
                    # work for a person — flushed here, committed with the run.
                    question_task_id = await open_question_task(
                        db,
                        outcome=outcome,
                        client_id=task.client_id,
                        automation_id=task.id,
                        run_id=run.id,
                        source="cron_agent",
                    )
                    output_data["task_id"] = question_task_id
                elif isinstance(outcome, Proposed):
                    output_data["action_ids"] = outcome.action_ids
                    # Paid orders an unattended run was refused (SR-02): shown to the
                    # person who reads the run, who has to place them.
                    output_data["held"] = list(outcome.held)

                run.status = RunStatus.success
                run.output_text = end.reply
                run.output_data = output_data
                run.input_tokens = end.usage.input_tokens or 0
                run.output_tokens = end.usage.output_tokens or 0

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
            await _deliver(db, task, run)


async def _deliver(db, task, run) -> None:
    """Deliver the run's output — durably, and only on success.

    The turn booked the usage row itself (``UnattendedUsageSink``), for every run
    that reached the model, success or not. Delivery still happens only on
    success: the outcome's own checks guarantee success means a clean,
    non-interactive report, never junk.

    ``deliver_output`` only flushes, and the worker session's close rolls back
    anything uncommitted, so delivery needs the explicit commit below.
    """
    from fleetmule_core.models.scheduled_task import RunStatus  # noqa: PLC0415

    if run.status != RunStatus.success:
        return
    task_id, run_id = task.id, run.id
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
