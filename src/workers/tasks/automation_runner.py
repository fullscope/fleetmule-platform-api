"""Tier 1 — Deterministic automation task runner."""

import time
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.carrier import (
    CDL_CATEGORY,
    DOC_CATEGORY_PREFIX,
    MEDICAL_EXAMINER_ALERT_CATEGORY,
)
from fleetmule_core.models.scheduled_task import ScheduledTaskType

from src.settings import settings
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

# A run in "running" status older than this many seconds is considered a zombie
# (worker was killed mid-execution). Must be greater than task time_limit (2100s —
# see execute_automation's per-task override below, needed for the ~1030-1290s
# document_ai_backfill runs). 2400s keeps a 300s buffer so the reap-zombie-
# automation-runs beat job (every 300s) doesn't race a run that just finished
# at the hard limit.
_ZOMBIE_THRESHOLD_SECONDS = 2400


def _ensure_utc(dt: datetime) -> datetime:
    """Attach UTC tzinfo to naive datetimes; pass-through aware ones."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


@app.task(
    name="src.workers.tasks.automation_runner.execute_automation",
    # Per-task override — well above the global 240s/300s defaults in
    # celery_app.py. document_ai_backfill runs (50-document batch cap) have
    # been observed taking ~1030-1290s (17-21 min) in production; 1800s/2100s
    # gives headroom without changing limits for every other Celery task.
    soft_time_limit=1800,
    time_limit=2100,
    # Only retry on SoftTimeLimitExceeded — hard kills (SIGKILL) are handled
    # by the zombie-run reclaim path in the idempotency guard on re-dispatch.
    # Exception is NOT listed here because a generic retry with the same run_id
    # would immediately bail on the idempotency guard (status=running).
    # Instead, errors are written to the run record and the scheduler creates
    # a fresh run on the next poll.
    dont_autoretry_for=(Exception,),
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
)
def execute_automation(task_id: int, run_id: int):
    """Execute a deterministic (Tier 1) automation."""
    try:
        run_async(_execute_automation_async(task_id, run_id))
    except SoftTimeLimitExceeded:
        # SoftTimeLimitExceeded is raised in the sync wrapper, interrupting
        # run_until_complete before the async exception handler can write
        # status=failed. Mark the run as timed-out now, then re-raise so
        # Celery records the task as failed (not retried).
        run_async(_mark_run_timeout(run_id))
        raise


async def _execute_automation_async(task_id: int, run_id: int):
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from sqlalchemy import text

    async with get_async_db() as db:
        task = await db.get(ScheduledTask, task_id)

        if not task:
            logger.error(
                "automation_runner_missing_records",
                task_id=task_id,
                run_id=run_id,
            )
            return

        # Idempotency guard — use SELECT FOR UPDATE SKIP LOCKED to prevent
        # a redelivered Celery task from re-executing an already-running or
        # completed run (e.g. after SIGTERM on a rolling deploy).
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
            # Re-fetch task after rollback: rollback() expires ALL in-session
            # objects regardless of expire_on_commit. Reading an expired attribute
            # (e.g. task.task_type) in an async context raises MissingGreenlet.
            task = await db.get(ScheduledTask, task_id)
            if task is None:
                logger.error(
                    "automation_runner_missing_records",
                    task_id=task_id,
                    run_id=run_id,
                )
                return
            run_obj = await db.get(ScheduledTaskRun, run_id)
            result_row = (run_obj.status,) if run_obj else None

        if result_row is None:
            # Row is locked by another worker or doesn't exist — skip
            logger.info(
                "automation_runner_run_locked_or_missing",
                task_id=task_id,
                run_id=run_id,
            )
            return

        current_status = result_row[0]

        if current_status == RunStatus.success:
            # Already completed successfully — skip.
            logger.info(
                "automation_runner_run_already_processed",
                task_id=task_id,
                run_id=run_id,
                status=current_status,
            )
            return

        run = await db.get(ScheduledTaskRun, run_id)
        if not run:
            logger.error(
                "automation_runner_missing_records",
                task_id=task_id,
                run_id=run_id,
            )
            return

        if current_status == RunStatus.running:
            # Could be a live worker or a zombie left by a killed ECS task.
            # Reclaim the run if it has been stuck longer than the hard time limit.
            elapsed = (
                (datetime.now(UTC) - _ensure_utc(run.started_at)).total_seconds()
                if run.started_at
                else _ZOMBIE_THRESHOLD_SECONDS + 1
            )
            if elapsed < _ZOMBIE_THRESHOLD_SECONDS:
                # Another worker appears to be actively executing — skip.
                logger.info(
                    "automation_runner_run_locked_active",
                    task_id=task_id,
                    run_id=run_id,
                    elapsed_s=int(elapsed),
                )
                return
            # Zombie run — reclaim it as failed so we can re-execute.
            logger.warning(
                "automation_runner_run_zombie_reclaimed",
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
            # Previously failed — re-execute (e.g. manual retry via Trigger Now).
            logger.info(
                "automation_runner_run_retrying",
                task_id=task_id,
                run_id=run_id,
            )

        run.status = RunStatus.running
        run.started_at = datetime.now(UTC)
        # A run started over starts clean. A failed attempt's finish and message
        # would otherwise stay on it, and on a success read as that failure.
        run.finished_at = None
        run.duration_ms = None
        run.error_message = None
        db.add(run)
        await db.commit()

        skip_delivery = False
        notification_dedup_key: str | None = None
        try:
            handler = AUTOMATION_HANDLERS.get(task.task_type)
            if not handler:
                raise ValueError(f"No handler for task type: {task.task_type}")

            result = await handler(db, task, run)

            run.status = RunStatus.success
            run.output_text = result.get("output_text", "")
            run.output_data = result.get("output_data")
            # A handler that decided nothing should reach the user this run
            # (e.g. no follow-up signal fired) still records its reasoning on
            # the run, but the run's output must not be sent anywhere.
            skip_delivery = bool(result.get("skip_delivery"))
            # A handler whose output must not repeat within its period names
            # the key here; the delivery layer applies it to the in-app row.
            notification_dedup_key = result.get("notification_dedup_key")

        except SoftTimeLimitExceeded:
            # Let the Celery soft-timeout propagate to the sync wrapper
            # (execute_automation), which marks the run as ``timeout`` via
            # _mark_run_timeout. Catching it in the broad handler below would
            # record the run as ``failed`` with an empty error message
            # (str(SoftTimeLimitExceeded()) == "").
            raise
        except Exception as exc:
            logger.error(
                "automation_runner_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            # Roll back any partial writes from the failed handler before
            # writing the failure status — asyncpg leaves the session in a
            # broken state after any DB error and every subsequent query will
            # raise InFailedSQLTransactionError until an explicit ROLLBACK.
            error_message = str(exc)
            await db.rollback()
            # Re-fetch run and task after rollback: SQLAlchemy expires ALL
            # in-session objects on rollback() regardless of expire_on_commit.
            # Reading an expired attribute (e.g. run.started_at) in an async
            # context raises MissingGreenlet — the root cause of the stuck-run
            # bug.  Fresh fetches guarantee clean, non-expired objects.
            run = await db.get(ScheduledTaskRun, run_id)
            task = await db.get(ScheduledTask, task_id)
            if run is None:
                logger.error(
                    "automation_runner_run_missing_after_rollback",
                    task_id=task_id,
                    run_id=run_id,
                )
                return
            run.status = RunStatus.failed
            run.error_message = error_message

        run.finished_at = datetime.now(UTC)
        started = run.started_at  # read once — safe on the freshly-fetched object
        if started:
            run.duration_ms = int(
                (run.finished_at - _ensure_utc(started)).total_seconds() * 1000
            )

        try:
            db.add(run)
            await db.commit()

            # Update task stats (task may be None if re-fetch failed above)
            if task is not None:
                task.last_run_at = started
                task.run_count = (task.run_count or 0) + 1
                db.add(task)
                await db.commit()
        except Exception:
            # A commit failure here (e.g. a serialisation error or connection
            # drop) must not leave the session permanently broken.  Roll back
            # so the context-manager can close cleanly, then re-raise so
            # Celery marks the task as failed.
            logger.error(
                "automation_runner_commit_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            await db.rollback()
            raise

        # Deliver output if successful
        if run.status == RunStatus.success and not skip_delivery:
            try:
                from fleetmule_core.services.tasks_service import deliver_output

                await deliver_output(
                    db, task, run, notification_dedup_key=notification_dedup_key
                )
                # deliver_output only flushes, and the session close at the
                # end of this task rolls back anything uncommitted — without
                # this commit the delivery ledger (run.delivered_channels)
                # and the in-app notification rows never persist.
                await db.commit()
            except Exception:
                logger.error(
                    "automation_delivery_error",
                    task_id=task_id,
                    run_id=run_id,
                    exc_info=True,
                )
                await db.rollback()


@app.task(
    name="src.workers.tasks.automation_runner.reap_zombie_runs",
    soft_time_limit=60,
    time_limit=90,
    max_retries=0,
)
def reap_zombie_runs():
    """Periodic beat task: reset runs stuck in 'running' for > time_limit seconds.

    Workers killed with SIGKILL (OOM, ECS replace) cannot write their own
    failure status. This task catches those orphans every 5 minutes and marks
    them as 'failed' so they appear correctly in the UI and don't block future
    runs via the idempotency guard.
    """
    run_async(_reap_zombie_runs_async())


async def _reap_zombie_runs_async() -> None:
    from sqlalchemy import text

    cutoff = datetime.now(UTC) - timedelta(seconds=_ZOMBIE_THRESHOLD_SECONDS)

    async with get_async_db() as db:
        result = await db.execute(
            text(
                "UPDATE scheduled_task_runs "
                "SET status = 'failed', "
                "    finished_at = NOW(), "
                "    error_message = 'Auto-reclaimed by zombie reaper: worker killed before completion' "
                "WHERE status = 'running' "
                "  AND (started_at IS NULL OR started_at < :cutoff) "
                "RETURNING id"
            ),
            {"cutoff": cutoff},
        )
        reaped_ids = [row[0] for row in result.fetchall()]
        if reaped_ids:
            await db.commit()
            logger.warning(
                "automation_runner_zombie_runs_reaped",
                count=len(reaped_ids),
                run_ids=reaped_ids,
            )


async def _mark_run_timeout(run_id: int) -> None:
    """Best-effort: mark a run as timed-out after SoftTimeLimitExceeded."""
    from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun

    try:
        async with get_async_db() as db:
            run = await db.get(ScheduledTaskRun, run_id)
            if run and run.status == RunStatus.running:
                run.status = RunStatus.timeout
                run.finished_at = datetime.now(UTC)
                run.error_message = "Timed out: exceeded 1800s soft limit"
                if run.started_at:
                    run.duration_ms = int(
                        (run.finished_at - _ensure_utc(run.started_at)).total_seconds()
                        * 1000
                    )
                db.add(run)
                await db.commit()
                logger.warning(
                    "automation_runner_run_timed_out",
                    run_id=run_id,
                )
    except Exception:
        logger.error(
            "automation_runner_timeout_mark_failed",
            run_id=run_id,
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Automation Handlers
# ---------------------------------------------------------------------------

# Compliance-scan report formatting helpers ---------------------------------

_SEVERITY_EMOJI = {"critical": "🔴", "warning": "🟡", "info": "🔵"}
_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
_SEVERITY_UNKNOWN_EMOJI = "•"


def _severity_emoji(severity: str) -> str:
    return _SEVERITY_EMOJI.get(severity, _SEVERITY_UNKNOWN_EMOJI)


def _humanize_category(cat: str) -> str:
    """Turn a raw alert category string into a display-friendly label."""
    if cat == CDL_CATEGORY:
        return "CDL"
    if cat.startswith(DOC_CATEGORY_PREFIX):
        return cat[len(DOC_CATEGORY_PREFIX) :]
    if cat == MEDICAL_EXAMINER_ALERT_CATEGORY:
        return "Medical examiner"
    return cat


def _format_due(due_date_str: str | None, today: date) -> str | None:
    """Render a human-friendly due-date phrase.

    e.g. "expires Jul 31 (in 6 days)", "expired Jun 30 (24 days ago)",
    "expires today". Returns None when there is no date or it can't be parsed.
    """
    if not due_date_str:
        return None
    try:
        due = date.fromisoformat(due_date_str)
    except ValueError:
        return None

    delta_days = (due - today).days
    # "%-d"/"%#d" (no leading zero) aren't portable across platforms — strip
    # a leading zero from the zero-padded day manually instead.
    month_day = due.strftime("%b %d").replace(" 0", " ")

    if delta_days == 0:
        return "expires today"
    if delta_days > 0:
        unit = "day" if delta_days == 1 else "days"
        return f"expires {month_day} (in {delta_days} {unit})"
    overdue_days = abs(delta_days)
    unit = "day" if overdue_days == 1 else "days"
    return f"expired {month_day} ({overdue_days} {unit} ago)"


def _severity_summary_line(by_severity: dict[str, int]) -> str:
    """e.g. '🔴 4 critical · 🟡 86 warning · 🔵 8 info' (only present severities)."""
    known = ("critical", "warning", "info")
    order = [sev for sev in known if sev in by_severity]
    order += sorted(sev for sev in by_severity if sev not in known)
    return " · ".join(
        f"{_severity_emoji(sev)} {by_severity[sev]} {sev}" for sev in order
    )


def _alert_line(item: dict, today: date) -> str:
    emoji = _severity_emoji(item["severity"])
    entity_part = f" — {item['entity_name']}" if item.get("entity_name") else ""
    due_str = _format_due(item.get("due_date"), today)
    if due_str:
        # Alert titles embed status wording ("Expiring in 6 Days", "Expired
        # 25 Days Ago") that duplicates the due phrase — show the humanized
        # category (document type) name instead.
        name = _humanize_category(item.get("category") or "") or item["title"]
        return f"{emoji} {name}{entity_part} · {due_str}"
    return f"{emoji} {item['title']}{entity_part}"


def _category_lines(by_category: dict[str, int], *, markdown: bool) -> list[str]:
    entries = sorted(
        ((_humanize_category(cat), count) for cat, count in by_category.items()),
        key=lambda entry: (-entry[1], entry[0]),
    )
    bullet = "- " if markdown else "• "
    lines = [f"{bullet}{name} — {count}" for name, count in entries[:5]]
    remaining = len(entries) - 5
    if remaining > 0:
        if markdown:
            # Blank line so the overflow note doesn't get lazily absorbed
            # into the last list item by the GFM renderer.
            lines.append("")
        lines.append(f"+{remaining} more categories")
    return lines


def _render_compliance_report(
    *,
    alert_count: int,
    delta_suffix: str,
    by_severity: dict[str, int],
    top_items: list[dict],
    by_category: dict[str, int],
    today: date,
    markdown: bool,
    client_id: int,
) -> str:
    """Render the compliance report body, shared by plain text and Telegram markdown.

    Only the section headers and the trailing deep-link section differ between
    the two — everything else (summary, alert lines, category lines) is
    identical so the 500-char in-app cut and email/telegram bodies stay in sync.
    """
    # In the markdown variant single newlines are soft breaks that GFM
    # renderers collapse into spaces, so standalone lines are separated by
    # blank lines and item lines are rendered as "- " list items (lists are
    # guaranteed one item per line).
    lines = [f"⚠️ {alert_count} active alerts{delta_suffix}"]
    sev_line = _severity_summary_line(by_severity)
    if sev_line:
        if markdown:
            lines.append("")
        lines.append(sev_line)

    lines.append("")
    lines.append("**Top alerts**" if markdown else "Top alerts:")
    if markdown:
        lines.append("")
    for item in top_items[:10]:
        alert_line = _alert_line(item, today)
        lines.append(f"- {alert_line}" if markdown else alert_line)
    remaining_alerts = len(top_items) - 10
    if remaining_alerts > 0:
        if markdown:
            lines.append("")
        lines.append(f"+{remaining_alerts} more alerts")

    if by_category:
        lines.append("")
        lines.append("**By category**" if markdown else "By category:")
        if markdown:
            lines.append("")
        lines.extend(_category_lines(by_category, markdown=markdown))

    if markdown:
        base_url = settings.FRONTEND_BASE_URL.rstrip("/")
        lines.append("")
        lines.append("View all alerts:")
        lines.append(f"{base_url}/carriers/{client_id}/compliance/alerts")

    return "\n".join(lines)


async def _handle_compliance_scan(db, task, run):
    """Handle compliance_scan for both system and custom tasks.

    System tasks: run the actual scan to generate/update Alert records.
    Custom tasks: read existing alerts and build a delivery report.
    """
    if task.is_system:
        return await _compliance_scan_system(db, task)
    return await _compliance_scan_report(db, task, run)


async def _compliance_scan_system(db, task):
    """System task: run the compliance scan engine, and the time-based sweeps.

    The sweeps ride along here rather than getting a beat entry of their own
    because they answer the same kind of question this scan already asks —
    what is true today that nobody has been told about — and because each is
    idempotent per period, so sharing the scan's cadence costs nothing.

    They are the producers for the events nothing else emits: everything else
    is woken by a change, and "a candidate has been stuck for three days" and
    "this document expires next month" are both facts about time passing that
    no state change announces.

    The scan's alerts are committed before any sweep starts, and each sweep
    runs in its own savepoint. A sweep that fails must not take the alert scan
    down with it — the alerts are what this task exists for, and the sweeps are
    what it grew — nor the sweeps after it. A new sweep is one more entry in
    ``sweeps`` below.
    """
    from fleetmule_core.services.compliance_service import generate_client_alerts

    # Read once: a failed sweep's savepoint rollback expires what it touched,
    # and reading an expired attribute in async code is IO.
    client_id = task.client_id

    scan_result = await generate_client_alerts(client_id, db)
    # The scan only flushes. Committed here, so nothing a sweep does below can
    # roll the alerts back.
    await db.commit()

    sweeps = []
    try:
        # Imported inside the guard, not above it. ``readiness_sweeps`` arrives
        # in a ``fleetmule-core`` release later than the pin this ships
        # against, and an ImportError raised at the top of this function takes
        # the *alert scan* down with it — the mandatory automation, for every
        # carrier, until the pin moves. That is the exact opposite of what the
        # docstring above promises, and it is why the sibling
        # ``_record_readiness_transitions`` imports inside its guard too.
        from fleetmule_core.services import readiness_sweeps

        sweeps += [
            ("stalled_candidates", readiness_sweeps.emit_stalled_candidates),
            ("expiring_documents", readiness_sweeps.notify_expiring_documents),
        ]
        # Tasks falling due tomorrow. Resolved by getattr because
        # fleetmule-core releases it after the pin this ships against; until
        # then it is skipped.
        due_soon = getattr(readiness_sweeps, "notify_tasks_due_soon", None)
        if due_soon is not None:
            sweeps.append(("tasks_due_soon", due_soon))
        # Past-due disputes onto their owner's list (ENG-628). Same arrangement:
        # skipped until the pin carries it.
        overdue_disputes = getattr(readiness_sweeps, "follow_up_overdue_disputes", None)
        if overdue_disputes is not None:
            sweeps.append(("overdue_disputes", overdue_disputes))
    except ImportError:
        logger.exception("compliance_scan_sweeps_failed", client_id=client_id)

    counts = {
        "stalled_candidates": 0,
        "expiring_documents": 0,
        "tasks_due_soon": 0,
        "overdue_disputes": 0,
    }
    for name, sweep in sweeps:
        counts[name] = await _run_scan_sweep(db, client_id, name, sweep)
    await db.commit()

    return {
        "output_text": (
            f"Compliance scan complete. "
            f"Generated: {scan_result['generated']}, "
            f"Updated: {scan_result['updated']}, "
            f"Resolved: {scan_result['auto_resolved']}, "
            f"Active: {scan_result['total_active']}."
        ),
        "output_data": {**scan_result, **counts},
    }


async def _run_scan_sweep(db, client_id: int, name: str, sweep) -> int:
    """Run one of the compliance scan's sweeps in a savepoint of its own.

    Logged and swallowed, deliberately: reporting the whole run failed would
    hide the alerts the scan has already committed from the automations page.
    The savepoint is what keeps a sweep that fails at the database — which on
    PostgreSQL aborts the transaction — from taking the sweeps after it down
    too, and it undoes only this sweep's own writes.
    """
    try:
        async with db.begin_nested():
            return await sweep(db, client_id)
    except Exception:
        logger.exception(
            "compliance_scan_sweeps_failed", client_id=client_id, sweep=name
        )
        return 0


async def _compliance_scan_report(db, task, run):
    """Custom task: read existing alerts and build a report for delivery."""
    from fleetmule_core.models.carrier import Alert, AlertStatus
    from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun
    from sqlmodel import select

    stmt = select(Alert).where(
        Alert.client_id == task.client_id,
        Alert.status == AlertStatus.active,
    )
    result = await db.exec(stmt)
    active_alerts = result.all()
    alert_count = len(active_alerts)

    today = datetime.now(UTC).date()

    by_category: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    top_items: list[dict] = []

    for alert in active_alerts:
        cat = (
            alert.category.value
            if hasattr(alert.category, "value")
            else str(alert.category)
        )
        sev = (
            alert.severity.value
            if hasattr(alert.severity, "value")
            else str(alert.severity)
        )
        by_category[cat] = by_category.get(cat, 0) + 1
        by_severity[sev] = by_severity.get(sev, 0) + 1
        top_items.append(
            {
                "category": cat,
                "severity": sev,
                "title": alert.title,
                "entity_name": alert.entity_name,
                "due_date": (
                    str(alert.due_date.date())
                    if alert.due_date and hasattr(alert.due_date, "date")
                    else str(alert.due_date)
                    if alert.due_date
                    else None
                ),
            }
        )

    top_items.sort(
        key=lambda item: (
            _SEVERITY_ORDER.get(item["severity"], 3),
            item["due_date"] or "9999-99-99",
        )
    )

    # Delta vs the most recent previous successful run of this scheduled task.
    prev_active_alerts: int | None = None
    if run is not None:
        prev_stmt = (
            select(ScheduledTaskRun)
            .where(
                ScheduledTaskRun.scheduled_task_id == task.id,
                ScheduledTaskRun.status == RunStatus.success,
                ScheduledTaskRun.output_data.is_not(None),
                ScheduledTaskRun.id != run.id,
            )
            .order_by(ScheduledTaskRun.id.desc())
            .limit(1)
        )
        prev_result = await db.exec(prev_stmt)
        prev_run = prev_result.first()
        if prev_run is not None:
            prev_active_alerts = (prev_run.output_data or {}).get("active_alerts")

    delta_suffix = ""
    if prev_active_alerts is not None and prev_active_alerts != alert_count:
        diff = alert_count - prev_active_alerts
        sign = "+" if diff > 0 else "-"
        delta_suffix = f" ({sign}{abs(diff)} since last run)"

    if alert_count == 0:
        output_text = "✅ All clear — no active compliance alerts."
        telegram_markdown = output_text
    else:
        report_kwargs = {
            "alert_count": alert_count,
            "delta_suffix": delta_suffix,
            "by_severity": by_severity,
            "top_items": top_items,
            "by_category": by_category,
            "today": today,
            "client_id": task.client_id,
        }
        output_text = _render_compliance_report(markdown=False, **report_kwargs)
        telegram_markdown = _render_compliance_report(markdown=True, **report_kwargs)

    return {
        "output_text": output_text,
        "output_data": {
            "active_alerts": alert_count,
            "by_category": by_category,
            "by_severity": by_severity,
            "items": top_items,
            "telegram_markdown": telegram_markdown,
            "previous_active_alerts": prev_active_alerts,
        },
    }


_INACTIVE_FOLLOWUP = "inactive_candidate_followup"


async def _handle_inactive_candidate_followup(db, task, _run):
    """Find candidates with no recent activity and optionally auto-archive stale ones.

    "Last seen" is the newest of every signal that means a human touched the
    candidate: the carrier-wide ``Activity`` feed, the candidate's own
    ``CandidateActivity`` timeline (stage changes, notes, emails — what the
    recruiter actually sees on the driver page), and the moment they submitted
    their application. Reading only the ``Activity`` feed archived candidates
    who were plainly active: ``advance_stage`` writes a ``CandidateActivity``
    row for every stage change but only writes an ``Activity`` row when the new
    stage is ``active``/``inactive``, so a lead who finished their application
    and auto-advanced to ``screening`` left no trace here at all and fell back
    to ``created_at`` — their lead-creation date, usually already past the
    archive threshold.
    """
    from fleetmule_core.models.candidate import CandidateActivity
    from fleetmule_core.models.carrier import Activity
    from fleetmule_core.models.driver import Driver, DriverStatus
    from fleetmule_core.models.driver_application import DriverApplication
    from fleetmule_core.services import driver_archive
    from sqlmodel import func, select

    from src.services.scheduled_task_config import config_int

    inactive_hours = config_int(task, _INACTIVE_FOLLOWUP, "inactive_hours")
    archive_after_hours = config_int(task, _INACTIVE_FOLLOWUP, "archive_after_hours")

    now = datetime.now(UTC)
    inactive_cutoff = now - timedelta(hours=inactive_hours)
    archive_cutoff = now - timedelta(hours=archive_after_hours)

    # Pipeline stages considered "early" (candidates still being worked)
    early_stages = [
        DriverStatus.lead,
        DriverStatus.screening,
        DriverStatus.background_check,
    ]

    stmt = select(Driver).where(
        Driver.client_id == task.client_id,
        Driver.status.in_(early_stages),
    )
    result = await db.exec(stmt)
    candidates = result.all()

    if not candidates:
        return {
            "output_text": "No early-pipeline candidates found.",
            "output_data": {"inactive": [], "archived": []},
        }

    candidate_ids = [c.id for c in candidates]

    # Fetch latest Activity.created_at per driver entity_id for entity_type="driver"
    latest_activity_stmt = (
        select(Activity.entity_id, func.max(Activity.created_at).label("last_activity"))
        .where(
            Activity.client_id == task.client_id,
            Activity.entity_type == "driver",
            Activity.entity_id.in_(candidate_ids),
        )
        .group_by(Activity.entity_id)
    )
    activity_result = await db.exec(latest_activity_stmt)
    activity_map: dict[int, datetime] = {
        row.entity_id: row.last_activity for row in activity_result.all()
    }

    # Fetch latest CandidateActivity.created_at per driver. This table has no
    # client_id of its own; it is scoped by driver_id, and candidate_ids came
    # from the client-scoped query above, so tenant isolation holds.
    latest_candidate_activity_stmt = (
        select(
            CandidateActivity.driver_id,
            func.max(CandidateActivity.created_at).label("last_activity"),
        )
        .where(CandidateActivity.driver_id.in_(candidate_ids))
        .group_by(CandidateActivity.driver_id)
    )
    candidate_activity_result = await db.exec(latest_candidate_activity_stmt)
    candidate_activity_map: dict[int, datetime] = {
        row.driver_id: row.last_activity for row in candidate_activity_result.all()
    }

    # Submitting an application is itself proof of life, and it is recorded even
    # when the carrier has auto-advance turned off (so no stage-change row is
    # written at all).
    submitted_stmt = select(
        DriverApplication.driver_id, DriverApplication.submitted_at
    ).where(
        DriverApplication.driver_id.in_(candidate_ids),
        DriverApplication.submitted_at.is_not(None),
    )
    submitted_result = await db.exec(submitted_stmt)
    submitted_map: dict[int, datetime] = {
        row.driver_id: row.submitted_at for row in submitted_result.all()
    }

    inactive_list = []
    archived_list = []

    for driver in candidates:
        # "Last seen" is the newest signal of any kind; created_at is only the
        # floor for a candidate who has no recorded activity whatsoever.
        signals = [
            activity_map.get(driver.id),
            candidate_activity_map.get(driver.id),
            submitted_map.get(driver.id),
            driver.created_at,
        ]
        known = [_ensure_utc(s) for s in signals if s is not None]
        last_seen = max(known) if known else None

        if last_seen is None or last_seen > inactive_cutoff:
            # Still active — skip
            continue

        hours_inactive = int((now - last_seen).total_seconds() / 3600)

        if last_seen <= archive_cutoff:
            # Auto-archive. The archive entry on the candidate's own timeline
            # says why — without one the driver page showed an archived
            # candidate with no explanation, which read as an unattributed
            # recruiter action. The report names the stage the candidate
            # was archived from, so read it before archive() overwrites it.
            stage = (
                driver.status.value
                if hasattr(driver.status, "value")
                else str(driver.status)
            )
            await driver_archive.archive(
                db,
                driver=driver,
                actor=None,
                reason=(
                    "Auto-archived by the Inactive Candidate Follow-up "
                    f"automation — no activity for {hours_inactive}h"
                ),
                now=now,
                extra_metadata={
                    "auto": True,
                    "scheduled_task_id": task.id,
                    "hours_inactive": hours_inactive,
                    "archive_after_hours": archive_after_hours,
                },
            )
            archived_list.append(
                {
                    "driver_id": driver.id,
                    "name": f"{driver.first_name} {driver.last_name}",
                    "stage": stage,
                    "hours_inactive": hours_inactive,
                }
            )
        else:
            inactive_list.append(
                {
                    "driver_id": driver.id,
                    "name": f"{driver.first_name} {driver.last_name}",
                    "stage": driver.status.value
                    if hasattr(driver.status, "value")
                    else str(driver.status),
                    "hours_inactive": hours_inactive,
                }
            )

    if archived_list:
        await db.commit()

    lines = [
        "Inactive Candidate Follow-up Report:\n",
        f"Inactive threshold: {inactive_hours}h | Auto-archive threshold: {archive_after_hours}h\n",
    ]
    if inactive_list:
        lines.append(f"INACTIVE — needs follow-up ({len(inactive_list)}):")
        for c in inactive_list:
            lines.append(
                f"  - {c['name']} (stage: {c['stage']}, inactive {c['hours_inactive']}h)"
            )
    if archived_list:
        lines.append(f"\nAUTO-ARCHIVED ({len(archived_list)}):")
        for c in archived_list:
            lines.append(
                f"  - {c['name']} (stage: {c['stage']}, inactive {c['hours_inactive']}h)"
            )
    if not inactive_list and not archived_list:
        lines.append("All early-pipeline candidates have recent activity.")

    return {
        "output_text": "\n".join(lines),
        "output_data": {"inactive": inactive_list, "archived": archived_list},
    }


async def _handle_weekly_kpi_report(db, task, _run):
    """Aggregate fleet KPIs over the configured rolling period."""
    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.models.driver import Driver, DriverStatus
    from fleetmule_core.models.driver_application import DriverApplication
    from sqlmodel import func, select

    from src.services.scheduled_task_config import config_int

    days = config_int(task, "weekly_kpi_report", "days")

    now = datetime.now(UTC)
    period_start = now - timedelta(days=days)

    # --- Drivers created in period ---
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.created_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_created = result.one()

    # --- Applications submitted in period ---
    # Join DriverApplication → Driver to scope by client_id
    stmt = (
        select(func.count())
        .select_from(DriverApplication)
        .join(Driver, Driver.id == DriverApplication.driver_id)
        .where(
            Driver.client_id == task.client_id,
            DriverApplication.submitted_at.isnot(None),
            DriverApplication.submitted_at >= period_start,
        )
    )
    result = await db.exec(stmt)
    applications_submitted = result.one()

    # --- Drivers moved to active stage in period ---
    # NOTE: Approximation — counts active drivers with updated_at in period.
    # May include drivers who were already active but had a profile update.
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.status == DriverStatus.active,
        Driver.updated_at.isnot(None),
        Driver.updated_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_activated = result.one()

    # --- Documents uploaded in period ---
    stmt = select(func.count()).where(
        EntityDocument.client_id == task.client_id,
        EntityDocument.created_at >= period_start,
    )
    result = await db.exec(stmt)
    documents_uploaded = result.one()

    # --- MVR results in period ---
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.mvr_result == "pass",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_pass = result.one()

    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.mvr_result == "fail",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_fail = result.one()

    output_data = {
        "period_days": days,
        "drivers_created": drivers_created,
        "applications_submitted": applications_submitted,
        "drivers_activated": drivers_activated,
        "documents_uploaded": documents_uploaded,
        "mvr_pass": mvr_pass,
        "mvr_fail": mvr_fail,
    }

    lines = [
        f"Weekly KPI Report — Last {days} Days\n",
        f"  New drivers added:         {drivers_created}",
        f"  Applications submitted:    {applications_submitted}",
        f"  Drivers moved to active:   {drivers_activated}",
        f"  Documents uploaded:        {documents_uploaded}",
        f"  MVR results — Pass:        {mvr_pass}",
        f"  MVR results — Fail:        {mvr_fail}",
    ]

    return {
        "output_text": "\n".join(lines),
        "output_data": output_data,
    }


async def _handle_fmcsa_auto_sync(db, task, _run):
    """System task: sync FMCSA data for the client."""
    from fleetmule_core.integrations.fmcsa import get_socrata_service
    from fleetmule_core.services import client_service, fleet_service

    # client_service.find_by_id filters deleted_at — a soft-deleted carrier
    # must never be synced or notified (the raw Active-Record Client.find
    # would still return it).
    client_obj = await client_service.find_by_id(db, task.client_id)
    if client_obj is None:
        return {
            "output_text": "Skipped: client not found or has been deleted.",
            "output_data": {"status": "skipped", "reason": "client_deleted_or_missing"},
        }
    if not client_obj.usdot_number:
        return {
            "output_text": "Skipped: client has no USDOT number configured.",
            "output_data": {"status": "skipped", "reason": "no_usdot"},
        }

    service = get_socrata_service()
    result = await service.sync_all(
        task.client_id,
        client_obj.usdot_number,
        db,
        link_fn=fleet_service.link_inspections_for_client,
    )

    # Build summary
    insp_count = result.get("inspections", {}).get("records_upserted", 0)
    insp_new_count = result.get("inspections", {}).get("records_created", 0)
    viol_count = result.get("violations", {}).get("records_upserted", 0)
    crash_count = result.get("crashes", {}).get("records_upserted", 0)
    linking = result.get("linking", {})
    driver_linked = linking.get("driver_linked", 0)
    vehicle_linked = linking.get("vehicle_linked", 0)

    errors = [k for k, v in result.items() if isinstance(v, dict) and "error" in v]
    status_str = "partial" if errors else "success"

    output_text = (
        f"FMCSA sync {status_str}. "
        f"Inspections: {insp_count}, Violations: {viol_count}, Crashes: {crash_count}. "
        f"Linked: {driver_linked} drivers, {vehicle_linked} vehicles."
    )
    if errors:
        output_text += f" Errors in: {', '.join(errors)}."

    insp_created_ids = result.get("inspections", {}).get("created_ids", [])
    await _notify_new_fmcsa_inspections(
        task.client_id, insp_new_count, insp_created_ids, db
    )

    return {
        "output_text": output_text,
        "output_data": result,
    }


async def _notify_new_fmcsa_inspections(
    client_id: int, new_count: int, inspection_ids: list[int], db
) -> None:
    """Fire the "N new FMCSA inspections" notification, if any were found.

    Shared by the scheduled auto-sync task and the manual "Sync" button on the
    compliance page (see ``sync_compliance_data`` in
    ``src/api/v1/endpoints/compliance.py``) — both call ``FMCSASocrataService
    .sync_all`` and should notify identically. Notification failures must
    never fail the sync itself, so errors are logged and swallowed.
    """
    if new_count <= 0:
        return

    from fleetmule_core.services.notification_service import (
        notify_fmcsa_inspections_synced,
    )

    try:
        await notify_fmcsa_inspections_synced(
            client_id=client_id,
            new_count=new_count,
            db=db,
            inspection_ids=inspection_ids,
        )
    except Exception as exc:
        logger.error(
            "fmcsa_inspections_synced_notify_failed",
            client_id=client_id,
            new_count=new_count,
            error=str(exc),
        )


# Cap per run so a single automation execution can't exceed the Celery soft
# time limit on a carrier with a large document backlog.
BACKFILL_BATCH_LIMIT = 50

# Wall-clock budget per run. The backfill shares the default worker's two
# slots with notifications and the domain-event relay; at ~30-45 s of model
# time per document, 50 documents filled the whole 1800 s soft limit, and two
# carriers' runs at once stalled both for half an hour (2026-10-13). A run
# stops starting new documents once this is spent and leaves the rest for
# the next run; newly uploaded documents are extracted on upload regardless.
BACKFILL_TIME_BUDGET_SECONDS = 300

# Repair-pass candidate window — matches the extraction plausibility bound
# (``_is_plausible_expiry``'s ``max_past_days``) so any ``expiry_date`` this
# far in the past on a document that already has extracted_data is treated
# as a suspect bad extraction worth re-running now that the extractor has
# grounding/validation. Marker key persisted on ``extracted_data`` prevents a
# still-implausible result from being retried every day.
REPAIR_EXPIRY_THRESHOLD_DAYS = 730
REPAIR_ATTEMPTED_MARKER = "_expiry_repair_attempted"
# Max keyset-pagination pages the repair pass will scan per run while looking
# for eligible candidates (each page is up to repair_budget * 3 rows).
_REPAIR_MAX_PAGES = 10
_REPAIR_EXPIRY_ONLY_FIELDS = frozenset({"test_date", "inspection_date"})
_REPAIR_TRUE_EXPIRY_FIELDS = frozenset(
    {"expiration_date", "registration_expiry", "license_expiration"}
)


async def _persist_backfill_extraction_error(
    db, document_id: int, error_message: str, client_id: int
) -> None:
    """Persist an ``{"error": ...}`` blob after a failed extraction so the
    ``extracted_data IS NULL`` backfill query excludes this document on the
    next daily run — otherwise a permanently broken document (e.g. one that
    points at a deleted S3 object) is re-attempted forever.

    Must be called immediately after catching an exception from
    ``extract_document_data``. asyncpg leaves the session's transaction in a
    state that rejects any further query until an explicit ``ROLLBACK`` —
    without it, the very next ORM access (even a simple attribute read) can
    raise ``sqlalchemy.exc.PendingRollbackError``, which — left uncaught —
    aborts the whole per-carrier run instead of just this one document. We
    roll back first, then re-fetch a clean copy of the document to write the
    error blob on.
    """
    from fleetmule_core.models.document import EntityDocument

    await db.rollback()
    try:
        doc = await EntityDocument.find(db, document_id)
        if doc is None:
            return
        # Merge rather than replace — for repair-pass documents (which by
        # definition already have extracted_data), a transient failure here
        # must not destroy the previously extracted fields. This is also
        # safe for the primary pass, where extracted_data is always None
        # going in.
        doc.extracted_data = {**(doc.extracted_data or {}), "error": error_message}
        await doc.save(db)
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        logger.error(
            "document_ai_backfill_error_persist_failed",
            client_id=client_id,
            document_id=document_id,
            exc_info=True,
        )
        # Clear the transaction again so the caller's loop can move on to
        # the next document instead of cascading into every subsequent
        # query for the rest of the batch.
        await db.rollback()


async def _process_backfill_document(
    db, document_id: int, client_id: int, *, trigger: str
) -> dict:
    """Run AI extraction on one document; shared by the primary (never-
    extracted) batch and the repair pass in :func:`_handle_document_ai_backfill`,
    and by ``cdl_extraction`` for a CDL read when it is filed. ``trigger`` is
    recorded on the usage row, so a read is attributed to what caused it.

    Records Document AI usage regardless of success/failure (partial usage
    still counts toward the carrier's credit limit) and, on failure, persists
    an ``{"error": ...}`` blob via :func:`_persist_backfill_extraction_error`
    (which also rolls back the session). ``SoftTimeLimitExceeded`` is never
    swallowed here — it always propagates.

    Returns a dict with ``status`` one of:
    - ``"missing"`` — the document was deleted mid-run; nothing to do.
    - ``"failed"`` — extraction raised; ``error`` holds the message.
    - ``"success"`` — extraction completed; ``expiry_before``/``expiry_after``
      hold the document's ``expiry_date`` immediately before and after.
    """
    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.services.docs.documents import extract_document_data
    from fleetmule_core.services.usage.constants import (
        CATEGORY_DOCUMENT_AI,
        SOURCE_DOC_EXTRACTION,
    )
    from fleetmule_core.services.usage.usage_service import record_usage

    doc = await EntityDocument.find(db, document_id)
    if doc is None:
        # Deleted mid-run — nothing to extract or persist an error onto.
        logger.warning(
            "document_ai_backfill_document_missing",
            client_id=client_id,
            document_id=document_id,
        )
        return {"status": "missing"}

    expiry_before = doc.expiry_date
    usage_out: list[tuple[int, int]] = []
    try:
        await extract_document_data(db, doc.id, usage_out=usage_out)
    except SoftTimeLimitExceeded:
        # Never swallow a Celery soft-timeout here — let it propagate so the
        # outer run is marked as timed-out (automation_runner_run_timed_out /
        # _mark_run_timeout) instead of silently continuing to burn through
        # the rest of the batch past the hard limit.
        raise
    except Exception as exc:
        error_message = str(exc)
        logger.warning(
            "document_ai_backfill_extraction_failed",
            client_id=client_id,
            document_id=document_id,
            error=error_message,
        )
        await _persist_backfill_extraction_error(
            db, document_id, error_message, client_id
        )
        result = {"status": "failed", "error": error_message}
    else:
        # ENG-444: a document the backfill just extracted may be an MVR/PSP
        # screening report — link it onto its driver and dispatch the AI
        # screening review, same as the interactive upload path. Running this
        # here (in the shared helper) covers both the primary batch and the
        # repair pass, so a repaired report is re-linked/re-reviewed too.
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        await link_and_dispatch_screening_review(db, doc)

        # A medical card the backfill just read gets its examiner checked
        # against the National Registry in the background. Own best-effort
        # block; already inside a worker, so a plain ``.delay``. An already
        # expired card (the repair pass re-reads cards up to two years old) is
        # not worth a paid lookup.
        try:
            from src.services.examiner_verification import (
                dispatch_examiner_verification,
            )

            expiry = doc.expiry_date
            if expiry is not None and expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=UTC)
            # By calendar day: a card expiring today is still valid.
            if (
                expiry is None
                or expiry.astimezone(UTC).date() >= datetime.now(UTC).date()
            ):
                dispatch_examiner_verification(
                    doc, source="backfill", off_request=False
                )
        except Exception:
            logger.warning(
                "examiner_verification_dispatch_failed",
                document_id=doc.id,
                exc_info=True,
            )
        result = {
            "status": "success",
            "expiry_before": expiry_before,
            "expiry_after": doc.expiry_date,
        }

    # Record Document AI usage for the tokens consumed processing this
    # document — success or failure (partial usage still counts) — so the
    # caller's next check_credit_limit call reflects consumption so far.
    if usage_out:
        total_input = sum(t[0] for t in usage_out)
        total_output = sum(t[1] for t in usage_out)
        if total_input or total_output:
            try:
                await record_usage(
                    db=db,
                    carrier_id=client_id,
                    user_id=None,
                    category=CATEGORY_DOCUMENT_AI,
                    source=SOURCE_DOC_EXTRACTION,
                    input_tokens=total_input,
                    output_tokens=total_output,
                    # The model that answered the last vision call (entries
                    # are ``UsageEntry``: a 2-tuple that names its model).
                    model_spec=next(
                        (
                            m
                            for m in (
                                getattr(t, "model_spec", None)
                                for t in reversed(usage_out)
                            )
                            if m
                        ),
                        None,
                    ),
                    # Framework-priced; NULL (not silently low) when any
                    # call of the document was unpriced.
                    cost_usd=_total_cost(usage_out),
                    metadata={
                        "document_id": document_id,
                        "trigger": trigger,
                    },
                )
            except SoftTimeLimitExceeded:
                raise
            except Exception:
                logger.warning(
                    "document_ai_backfill_usage_record_failed",
                    client_id=client_id,
                    document_id=document_id,
                    exc_info=True,
                )

    return result


def _total_cost(usage_out) -> Decimal | None:
    """Sum of the entries' ``cost``; ``None`` when any entry is unpriced."""
    costs = [getattr(t, "cost", None) for t in usage_out]
    if any(c is None for c in costs):
        return None
    return sum(costs, Decimal(0))


def _repair_eligible(extracted_data) -> bool:
    """True if a document with far-past ``expiry_date`` is worth re-extracting.

    Excludes: non-dict/missing extracted_data, previously persisted error
    blobs, documents already marked with :data:`REPAIR_ATTEMPTED_MARKER`, and
    documents whose expiry plausibly came only from ``test_date``/
    ``inspection_date`` (Drug Test/DVIR effective dates, which are legitimately
    always in the past — see D5 in the automation-policy plan).
    """
    if not isinstance(extracted_data, dict):
        return False
    if "error" in extracted_data:
        return False
    if REPAIR_ATTEMPTED_MARKER in extracted_data:
        return False
    # Check truthiness, not just key presence — a field explicitly set to
    # None (e.g. {"test_date": "...", "expiration_date": None}) must not
    # count as "has a true expiry field", or Drug Test/DVIR docs lose their
    # exemption.
    has_expiry_only_field = any(
        extracted_data.get(f) for f in _REPAIR_EXPIRY_ONLY_FIELDS
    )
    has_true_expiry_field = any(
        extracted_data.get(f) for f in _REPAIR_TRUE_EXPIRY_FIELDS
    )
    if has_expiry_only_field and not has_true_expiry_field:
        return False
    return True


async def _handle_document_ai_backfill(db, task, _run):
    """System task: run AI extraction on never-extracted documents, then
    (budget permitting) repair a batch of already-extracted documents whose
    stored ``expiry_date`` looks like a bogus far-past extraction.

    Primary pass: selects up to ``BACKFILL_BATCH_LIMIT`` ``EntityDocument``
    rows — CDLs first, then oldest first — where ``extracted_data IS NULL``,
    excluding rejected documents and documents with no attached files. A
    failed extraction writes an ``{"error": ...}`` blob to ``extracted_data``
    (see ``_persist_backfill_extraction_error``), so broken documents are not
    re-attempted on every subsequent daily run.

    Repair pass: with whatever batch budget the primary pass didn't use,
    re-runs extraction on documents that already have ``extracted_data`` but
    whose ``expiry_date`` is more than ``REPAIR_EXPIRY_THRESHOLD_DAYS`` in the
    past — a signal (pre-dating the extractor's date-grounding/plausibility
    fix) that the stored date is bogus rather than a genuinely expired
    document. Each attempted document is marked with
    ``REPAIR_ATTEMPTED_MARKER`` (success or failure) so a still-implausible
    result is not retried every day; see ``_repair_eligible`` for the full
    exclusion list.

    Both passes share ``_process_backfill_document`` for the actual
    extraction/error-isolation/usage-recording logic. A single failing
    document cannot abort the rest of either batch. Both passes stop early
    once the carrier's monthly Document AI credit limit is exhausted.
    """
    import sqlalchemy as sa
    from fleetmule_core.models.document import (
        DocumentStatus,
        EntityDocument,
        EntityDocumentFile,
    )
    from fleetmule_core.services.usage.constants import CATEGORY_DOCUMENT_AI
    from fleetmule_core.services.usage.usage_service import check_credit_limit
    from sqlmodel import select

    # Capture as a plain int up front. `task` is an ORM object; a rollback
    # triggered later in the loop (see _persist_backfill_extraction_error)
    # expires ALL in-session objects, and re-reading an expired attribute
    # (e.g. task.client_id) in an async context can raise MissingGreenlet /
    # PendingRollbackError. Using a local variable sidesteps that entirely.
    client_id = task.client_id

    has_file_exists = (
        select(EntityDocumentFile.id)
        .where(EntityDocumentFile.document_id == EntityDocument.id)
        .exists()
    )

    # "Not yet extracted" must match both a true SQL NULL (columns added via
    # ALTER TABLE ADD COLUMN on rows that pre-date this feature) and a JSON
    # 'null' literal (SQLAlchemy's JSON type default is `none_as_null=False`,
    # so ORM writes of Python `None` are stored as JSON null, not SQL NULL).
    # NOTE: compare via a text cast — Postgres `json` has no `=` operator,
    # so `extracted_data == sa.JSON.NULL` would raise at runtime.
    not_yet_extracted = sa.or_(
        EntityDocument.extracted_data.is_(None),
        sa.cast(EntityDocument.extracted_data, sa.Text) == "null",
    )

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client_id,
            not_yet_extracted,
            EntityDocument.status != DocumentStatus.rejected,
            has_file_exists,
        )
        # A licence first: a paid MVR or PSP is checked against the number
        # read off the CDL on file, and with oldest-first alone a carrier with
        # a backlog never reached a new CDL (ENG-952). A superset of the CDL
        # slots, which only reorders and so costs nothing when it over-matches.
        .order_by(
            sa.case(
                (sa.func.lower(EntityDocument.document_type).like("%cdl%"), 0),
                else_=1,
            ),
            EntityDocument.created_at.asc(),
        )
        .limit(BACKFILL_BATCH_LIMIT)
    )
    result = await db.exec(stmt)
    docs = list(result.all())
    scanned = len(docs)
    # Capture IDs only — a rollback triggered mid-batch (after a failed
    # document) expires every ORM object loaded in this session, including
    # the rest of this list. Re-fetching by ID each iteration guarantees a
    # non-expired object regardless of what happened on a prior iteration.
    doc_ids = [d.id for d in docs]
    del docs

    extracted = 0
    expiry_captured = 0
    failed = 0
    credit_blocked = 0
    repaired = 0
    repair_failed = 0
    # True once any per-document rollback happens (see
    # _persist_backfill_extraction_error). A rollback expires every in-session
    # ORM object, including `task` and `_run` — both owned by the caller
    # (_execute_automation_async), which reads attributes off them (e.g.
    # `task.run_count`, `run.started_at`) after this handler returns. Without
    # refreshing them below, those reads would raise MissingGreenlet /
    # PendingRollbackError in the caller, turning a single bad document into
    # a run-ending crash even though the batch itself completed fine.
    any_rollback = False
    deferred = 0
    started = time.monotonic()

    def _budget_spent() -> bool:
        return time.monotonic() - started >= BACKFILL_TIME_BUDGET_SECONDS

    for i, doc_id in enumerate(doc_ids):
        if _budget_spent():
            deferred = scanned - i
            logger.info(
                "document_ai_backfill_time_budget_reached",
                client_id=client_id,
                deferred=deferred,
                budget_seconds=BACKFILL_TIME_BUDGET_SECONDS,
            )
            break
        allowed, used, limit = await check_credit_limit(
            db, client_id, CATEGORY_DOCUMENT_AI
        )
        if not allowed:
            credit_blocked = scanned - i
            logger.info(
                "document_ai_backfill_credit_exhausted",
                client_id=client_id,
                used=used,
                limit=limit,
                remaining=credit_blocked,
            )
            break

        doc_result = await _process_backfill_document(
            db, doc_id, client_id, trigger="document_ai_backfill"
        )
        if doc_result["status"] == "missing":
            continue
        if doc_result["status"] == "failed":
            failed += 1
            any_rollback = True
        else:
            extracted += 1
            if (
                doc_result["expiry_before"] is None
                and doc_result["expiry_after"] is not None
            ):
                expiry_captured += 1

    # Repair pass — consumes whatever batch budget the primary pass above
    # didn't use. Skipped entirely if the primary pass already used the full
    # BACKFILL_BATCH_LIMIT, or if the primary pass already hit the credit
    # limit (the first check_credit_limit in the repair loop would break
    # immediately anyway — don't waste the candidate queries).
    repair_budget = BACKFILL_BATCH_LIMIT - scanned
    if repair_budget > 0 and not credit_blocked and not _budget_spent():
        repair_threshold = datetime.now(UTC) - timedelta(
            days=REPAIR_EXPIRY_THRESHOLD_DAYS
        )
        # Docs the primary pass just extracted in this same run: if such a doc
        # already carried a far-past expiry_date that extraction didn't
        # overwrite, it now matches every repair predicate — skip it so one
        # run can't extract (and bill) the same document twice.
        primary_doc_id_set = set(doc_ids)
        # Keyset-paginate the candidate scan until `repair_budget` eligible
        # docs are collected or candidates run out. Pagination — not a single
        # generous LIMIT — is what prevents permanent starvation: some
        # ineligible classes cannot be excluded in SQL (docs whose far-past
        # expiry legitimately comes only from test_date/inspection_date, or
        # docs with an explicit-null true-expiry field alongside one), keep a
        # far-past expiry_date forever, and sort first under expiry_date ASC.
        # With a single LIMIT they consume the whole window once enough of
        # them accumulate; with pagination we simply walk past them.
        # _REPAIR_MAX_PAGES caps the walk so a pathological carrier cannot
        # turn this into an unbounded table scan. The marker/error SQL
        # exclusions below keep the walk short in the common case. Note: the
        # '%"error"%' LIKE could false-positive on a legitimately extracted
        # field value containing the substring "error" — acceptable, since
        # that just means the doc is skipped rather than repaired
        # (defense-in-depth _repair_eligible below is the same trade-off).
        chunk_size = max(repair_budget * 3, 1)
        cursor: tuple[datetime, int] | None = None
        repair_doc_ids: list[int] = []
        for _page in range(_REPAIR_MAX_PAGES):
            page_stmt = (
                select(
                    EntityDocument.id,
                    EntityDocument.expiry_date,
                    EntityDocument.extracted_data,
                )
                .where(
                    EntityDocument.client_id == client_id,
                    EntityDocument.expiry_date.is_not(None),
                    EntityDocument.expiry_date < repair_threshold,
                    EntityDocument.extracted_data.is_not(None),
                    sa.cast(EntityDocument.extracted_data, sa.Text) != "null",
                    EntityDocument.status != DocumentStatus.rejected,
                    has_file_exists,
                    sa.not_(
                        sa.cast(EntityDocument.extracted_data, sa.Text).like(
                            f'%"{REPAIR_ATTEMPTED_MARKER}"%'
                        )
                    ),
                    sa.not_(
                        sa.cast(EntityDocument.extracted_data, sa.Text).like(
                            '%"error"%'
                        )
                    ),
                )
                .order_by(EntityDocument.expiry_date.asc(), EntityDocument.id.asc())
                .limit(chunk_size)
            )
            if cursor is not None:
                page_stmt = page_stmt.where(
                    sa.or_(
                        EntityDocument.expiry_date > cursor[0],
                        sa.and_(
                            EntityDocument.expiry_date == cursor[0],
                            EntityDocument.id > cursor[1],
                        ),
                    )
                )
            page_rows = list((await db.exec(page_stmt)).all())
            if not page_rows:
                break
            for row_id, _row_expiry, row_extracted in page_rows:
                if row_id in primary_doc_id_set:
                    continue
                if _repair_eligible(row_extracted):
                    repair_doc_ids.append(row_id)
                    if len(repair_doc_ids) >= repair_budget:
                        break
            if len(repair_doc_ids) >= repair_budget or len(page_rows) < chunk_size:
                break
            cursor = (page_rows[-1][1], page_rows[-1][0])

        for i, doc_id in enumerate(repair_doc_ids):
            if _budget_spent():
                logger.info(
                    "document_ai_repair_time_budget_reached",
                    client_id=client_id,
                    deferred=len(repair_doc_ids) - i,
                )
                break
            allowed, used, limit = await check_credit_limit(
                db, client_id, CATEGORY_DOCUMENT_AI
            )
            if not allowed:
                # Fold into the same credit_blocked field the primary pass
                # reports through, so output_data doesn't under-report how
                # many documents were skipped due to credit exhaustion.
                credit_blocked += len(repair_doc_ids) - i
                logger.info(
                    "document_ai_repair_credit_exhausted",
                    client_id=client_id,
                    used=used,
                    limit=limit,
                    remaining=len(repair_doc_ids) - i,
                )
                break

            doc_result = await _process_backfill_document(
                db, doc_id, client_id, trigger="document_ai_backfill"
            )
            if doc_result["status"] == "missing":
                continue
            if doc_result["status"] == "failed":
                repair_failed += 1
                any_rollback = True
            else:
                repaired += 1

            # Mark attempted regardless of outcome — success or failure — so
            # a still-implausible result isn't retried on every subsequent
            # daily run. Re-fetch a fresh copy: `_process_backfill_document`
            # may have rolled back the session on failure.
            marked_doc = await EntityDocument.find(db, doc_id)
            if marked_doc is not None:
                merged = dict(marked_doc.extracted_data or {})
                merged[REPAIR_ATTEMPTED_MARKER] = datetime.now(UTC).isoformat()
                marked_doc.extracted_data = merged
                await marked_doc.save(db)

    if any_rollback:
        # Restore `task` (and `_run`, if given) to a fully-loaded state
        # before returning control to the caller — see the `any_rollback`
        # comment above for why this is required.
        try:
            await db.refresh(task)
            if _run is not None:
                await db.refresh(_run)
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            logger.warning(
                "document_ai_backfill_post_run_refresh_failed",
                client_id=client_id,
                exc_info=True,
            )

    output_data = {
        "scanned": scanned,
        "extracted": extracted,
        "expiry_captured": expiry_captured,
        "failed": failed,
        "credit_blocked": credit_blocked,
        "repaired": repaired,
        "repair_failed": repair_failed,
        "deferred": deferred,
    }
    output_text = (
        f"Document analysis complete. Scanned: {scanned}, "
        f"Extracted: {extracted}, Expiry captured: {expiry_captured}, "
        f"Failed: {failed}, Credit blocked: {credit_blocked}, "
        f"Repaired: {repaired}, Repair failed: {repair_failed}, "
        f"Deferred to next run: {deferred}."
    )

    return {
        "output_text": output_text,
        "output_data": output_data,
    }


# --- Proactive follow-up nudges -------------------------------------------

# Evaluation order is also the priority order: a fresh inspection with
# violations is the most compelling reason to reach out, a generic quiet
# spell the least. At most one nudge is sent per run.
#
# Every nudge must name the exact words that act on its offer. These
# messages are delivered straight to Telegram, so they never enter the
# assistant's own conversation history: a bare "yes please" arrives with
# nothing attached to it, while "check my permits" carries its own meaning.
_NUDGE_INSPECTIONS = "inspections"
_NUDGE_RECRUITING = "recruiting"
_NUDGE_QUIET = "quiet_carrier"

_NUDGE_DEFAULTS = {
    "inspection_lookback_days": 30,
    "inspection_cooldown_days": 30,
    "recruiting_lookback_days": 14,
    "recruiting_cooldown_days": 14,
    "quiet_after_days": 14,
    "quiet_cooldown_days": 14,
    "min_days_between_nudges": 7,
}

# Ceiling for every day-valued config knob. The cooldown ledger is derived
# from run history, so the largest configurable window must always fit in
# one bounded fetch of the task's ~daily runs.
_NUDGE_MAX_DAYS = 365


def _skip(reason: str, text: str) -> dict:
    return {
        "output_text": text,
        "output_data": {"nudge_type": None, "reason": reason},
        "skip_delivery": True,
    }


def _nudge_config(raw: dict | None) -> dict:
    """Overlay task.config onto the defaults, ignoring malformed values.

    The config JSON is hand-editable; a wrong-typed value must degrade to
    the default rather than fail the run daily and silence the feature,
    and an oversized value is clamped rather than allowed to outgrow the
    ledger window.
    """
    config = dict(_NUDGE_DEFAULTS)
    for key in _NUDGE_DEFAULTS:
        value = (raw or {}).get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            config[key] = min(value, _NUDGE_MAX_DAYS)
    return config


async def _nudge_history(db, task, now: datetime, window_days: int) -> list:
    """Successful runs of this task inside the cooldown window, newest first.

    The task is scheduled daily, so the window holds about one run per day;
    toggling the feature off and on adds the odd extra run. With every
    day-valued knob clamped to ``_NUDGE_MAX_DAYS``, a limit of the window
    plus that headroom always covers the window in one bounded fetch.
    """
    from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun
    from sqlmodel import select

    cutoff = now - timedelta(days=window_days)
    stmt = (
        select(ScheduledTaskRun)
        .where(
            ScheduledTaskRun.scheduled_task_id == task.id,
            ScheduledTaskRun.status == RunStatus.success,
            ScheduledTaskRun.created_at >= cutoff,
        )
        .order_by(ScheduledTaskRun.created_at.desc())
        .limit(window_days + 60)
    )
    result = await db.exec(stmt)
    return list(result.all())


def _carrier_older_than(client, now: datetime, days: int) -> bool:
    """Whether the carrier has existed for the whole lookback window.

    A younger carrier has no meaningful "nothing happened for N days" to
    talk about yet, so absence-based signals must not fire for it.
    """
    if client.created_at is None:
        return False
    return now - _ensure_utc(client.created_at) >= timedelta(days=days)


async def _eval_inspection_nudge(db, client, config: dict, now: datetime):
    """Recent roadside inspections with violations → offer ELD tracking."""
    from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation
    from sqlmodel import func, select

    lookback = config["inspection_lookback_days"]
    date_cutoff = (now - timedelta(days=lookback)).date()
    insp_where = (
        FmcsaInspection.client_id == client.id,
        FmcsaInspection.inspection_date >= date_cutoff,
    )
    with_violations = (
        await db.exec(
            select(func.count()).where(
                *insp_where, FmcsaInspection.total_violations_count > 0
            )
        )
    ).one()
    if with_violations == 0:
        return None

    total = (await db.exec(select(func.count()).where(*insp_where))).one()
    top_category = (
        await db.exec(
            select(FmcsaViolation.basic_category)
            .join(FmcsaInspection, FmcsaInspection.id == FmcsaViolation.inspection_id)
            .where(*insp_where, FmcsaViolation.basic_category.isnot(None))
            .group_by(FmcsaViolation.basic_category)
            .order_by(func.count().desc())
            .limit(1)
        )
    ).first()
    category_hint = f" (mostly {top_category})" if top_category else ""
    plural = "s" if total != 1 else ""
    return {
        "nudge_type": _NUDGE_INSPECTIONS,
        "message": (
            f"🔔 Heads up — your carrier had {total} roadside "
            f"inspection{plural} in the last {lookback} days, "
            f"{with_violations} with violations{category_hint}. Connecting "
            "your ELD lets me track these and warn you ahead of time. "
            'Reply "connect my ELD" and I\'ll walk you through it.'
        ),
        "metrics": {"inspections": total, "with_violations": with_violations},
    }


async def _eval_recruiting_nudge(db, client, config: dict, now: datetime):
    """No drivers added in the window → offer the application link for ads."""
    from fleetmule_core.models.driver import Driver
    from sqlmodel import select

    lookback = config["recruiting_lookback_days"]
    if not _carrier_older_than(client, now, lookback):
        return None

    # Existence probe, not a count — only "was anyone added" matters, and
    # LIMIT 1 stops at the first matching row.
    recently_added = (
        await db.exec(
            select(Driver.id)
            .where(
                Driver.client_id == client.id,
                Driver.created_at >= now - timedelta(days=lookback),
            )
            .limit(1)
        )
    ).first()
    if recently_added is not None:
        return None

    return {
        "nudge_type": _NUDGE_RECRUITING,
        "message": (
            f"👋 I noticed no new drivers were added in the last "
            f"{lookback} days. A Fleetmule application link in your ads "
            "puts applicants straight into your pipeline and shows which "
            "ads actually bring drivers. "
            'Reply "send my application link" and it\'s yours.'
        ),
        "metrics": {"lookback_days": lookback},
    }


async def _eval_quiet_carrier_nudge(db, client, config: dict, now: datetime):
    """Quiet activity feed → offer a permit check across the fleet.

    Only offered when the carrier has active vehicles — the offer is a
    unit-by-unit permit check, which is meaningless for an empty fleet.
    """
    from fleetmule_core.models.carrier import Activity
    from fleetmule_core.models.driver import Vehicle, VehicleStatus
    from sqlmodel import select

    quiet_days = config["quiet_after_days"]
    if not _carrier_older_than(client, now, quiet_days):
        return None

    recent_activity = (
        await db.exec(
            select(Activity.id)
            .where(
                Activity.client_id == client.id,
                Activity.created_at >= now - timedelta(days=quiet_days),
            )
            .limit(1)
        )
    ).first()
    if recent_activity is not None:
        return None

    has_vehicles = (
        await db.exec(
            select(Vehicle.id)
            .where(
                Vehicle.client_id == client.id,
                Vehicle.archived_at.is_(None),
                Vehicle.status == VehicleStatus.active,
            )
            .limit(1)
        )
    ).first()
    if has_vehicles is None:
        return None

    return {
        "nudge_type": _NUDGE_QUIET,
        "message": (
            f"👋 Your carrier profile has been quiet for about "
            f"{quiet_days} days. I can go through your units and find who "
            "is missing permits in which state. "
            'Reply "check my permits" and I\'ll start.'
        ),
        "metrics": {"quiet_days": quiet_days},
    }


async def _handle_proactive_followup(db, task, _run):
    """Send at most one proactive Molly follow-up when a retention signal fires.

    Cooldowns are derived from run history rather than stored state: a nudge
    counts as sent only if its run recorded a non-empty ``delivered_channels``,
    so a run whose delivery failed entirely does not consume the cooldown and
    the nudge is retried on the next daily run.
    """
    from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services.assistant_settings import (
        is_proactive_followups_enabled,
    )
    from sqlmodel import select

    now = datetime.now(UTC)
    config = _nudge_config(task.config)

    client = await db.get(Client, task.client_id)
    if client is None:
        return _skip("carrier_missing", "Carrier no longer exists.")

    # The settings toggle is re-checked at run time so a carrier that opted
    # out stays silent even if this task was left active by a stale write.
    if not is_proactive_followups_enabled(client.settings):
        return _skip(
            "disabled_for_carrier",
            "Proactive follow-ups are turned off for this carrier.",
        )

    # The ledger must look back far enough for every rule that reads it —
    # the min gap included, or a config with short cooldowns could re-send
    # inside the gap because the earlier send fell outside the window.
    max_window = max(
        config["inspection_cooldown_days"],
        config["recruiting_cooldown_days"],
        config["quiet_cooldown_days"],
        config["min_days_between_nudges"],
    )
    history = await _nudge_history(db, task, now, max_window + 1)

    last_sent: dict[str, datetime] = {}
    for past in history:
        past_type = (past.output_data or {}).get("nudge_type")
        if not past_type or not past.delivered_channels:
            continue
        if past_type not in last_sent:
            last_sent[past_type] = _ensure_utc(past.started_at or past.created_at)

    if last_sent:
        gap = timedelta(days=config["min_days_between_nudges"])
        if now - max(last_sent.values()) < gap:
            return _skip(
                "min_gap",
                "A follow-up went out recently — holding off to avoid spam.",
            )

    def _under_cooldown(nudge_type: str, cooldown_days: int) -> bool:
        sent_at = last_sent.get(nudge_type)
        return sent_at is not None and now - sent_at < timedelta(days=cooldown_days)

    evaluators = (
        (_NUDGE_INSPECTIONS, "inspection_cooldown_days", _eval_inspection_nudge),
        (_NUDGE_RECRUITING, "recruiting_cooldown_days", _eval_recruiting_nudge),
        (_NUDGE_QUIET, "quiet_cooldown_days", _eval_quiet_carrier_nudge),
    )
    nudge = None
    for nudge_type, cooldown_key, evaluate in evaluators:
        if _under_cooldown(nudge_type, config[cooldown_key]):
            continue
        nudge = await evaluate(db, client, config, now)
        if nudge is not None:
            break

    if nudge is None:
        return _skip("no_signal", "No follow-up needed today — nothing to flag.")

    # Delivery targets track the carrier's currently allow-listed Telegram
    # groups: the stored list is refreshed on every send so groups linked
    # after the toggle was flipped still receive nudges.
    group_ids = (
        await db.exec(
            select(BotAllowedGroup.telegram_group_id).where(
                BotAllowedGroup.client_id == task.client_id,
                BotAllowedGroup.is_active.is_(True),
            )
        )
    ).all()
    task.telegram_chat_ids = list(group_ids) or None
    db.add(task)

    logger.info(
        "proactive_followup_nudge_selected",
        task_id=task.id,
        client_id=task.client_id,
        nudge_type=nudge["nudge_type"],
        telegram_targets=len(group_ids),
    )

    return {
        "output_text": nudge["message"],
        "output_data": {"nudge_type": nudge["nudge_type"], **nudge["metrics"]},
    }


async def _handle_permit_inventory_fetch(db, task, _run):
    """System task: fetch every configured state permit portal's inventory.

    Queues the work; it does not do it.  Each fetch drives a real browser
    session against a state portal and carries a one-hour hard limit, while the
    ``permits`` queue is served by a single ``--pool=solo`` worker shared with
    Clearinghouse — so a handler that waited for its own fetches would hold an
    automation slot for hours and still finish no sooner.

    Three things keep the nightly sweep from burying that single-slot queue:

    * **The window.** Re-checked here, not just at schedule time: the automation
      queue can be backed up, or a restarted worker can drain a backlog hours
      late, and queueing browser work into the working day is exactly what the
      overnight window exists to prevent.
    * **The spread.** Carriers do not contend, because each holds a different
      minute inside the window (``permit_automation_service.sweep_slot``) rather
      than all becoming due at 23:00.
    * **The guards the permits screen already applies**, shared through
      ``permit_fetch_service.prepare_inventory_fetch`` — a portal with a live
      run, or one fetched in the last ten minutes, is skipped rather than queued
      a second time.

    A carrier's own portals are queued without delay and simply run in order.
    They used to be spaced with a Celery ``countdown``, which was wrong twice
    over: the queue serialises them anyway, so it bought no throughput, and
    ``fetch_full_inventory`` runs with ``acks_late=False`` — a countdown'd
    message is acked on receipt and held in the worker's memory, so every
    not-yet-due fetch was silently lost on a deploy or restart.

    Every row it creates carries ``audit_on_complete``, which is what separates
    this from a manual fetch: on completion the worker compares the snapshot to
    the fleet and alerts on — or, for a carrier that opted in, enrols — the
    in-service tractors the portal is missing.
    """
    from fleetmule_core.integrations.permits.registry import (
        PortalCapability,
        has_capability,
    )
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from fleetmule_core.services import client_service
    from fleetmule_core.services.permit_automation_service import in_sweep_window
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.services.permit_fetch_service import (
        FetchBlocked,
        dispatch_inventory_fetch,
        portal_label,
        prepare_inventory_fetch,
    )

    if not in_sweep_window():
        # Ran outside 23:00-07:00 US Eastern — the queue was backed up, or a
        # worker came back late and drained a backlog. Skip rather than put
        # hour-limited browser work in front of an operator's own click; the
        # schedule fires again tonight.
        logger.info("permit_inventory_sweep_outside_window", client_id=task.client_id)
        return {
            "output_text": "Skipped: outside the overnight permit-sweep window.",
            "output_data": {"status": "skipped", "reason": "outside_window"},
        }

    # A soft-deleted carrier must never have its state-portal credentials used.
    client_obj = await client_service.find_by_id(db, task.client_id)
    if client_obj is None:
        return {
            "output_text": "Skipped: client not found or has been deleted.",
            "output_data": {"status": "skipped", "reason": "client_deleted_or_missing"},
        }

    result = await db.execute(
        select(CarrierPermitConfig).where(
            CarrierPermitConfig.client_id == task.client_id,
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
    )
    configs = list(result.scalars().all())

    queued: list[str] = []
    skipped: dict[str, str] = {}

    for config in configs:
        permit_type = config.permit_type
        label = portal_label(str(permit_type))

        if not has_capability(permit_type, PortalCapability.LIST_VEHICLES):
            skipped[label] = "portal cannot list vehicles"
            continue

        # Check the credential here rather than letting the worker discover it:
        # a fetch dispatched without one occupies the browser queue only to fail,
        # and writes a failure onto the portal card that reads like an outage.
        credential = await resolve_permit_credential(db, task.client_id, permit_type)
        if credential is None:
            skipped[label] = "no credential configured"
            continue
        if not config.credential_verified:
            skipped[label] = "credential not verified"
            continue

        try:
            fetch = await prepare_inventory_fetch(
                db,
                client_id=task.client_id,
                permit_type=permit_type,
                requested_by=None,
                audit_on_complete=True,
            )
        except FetchBlocked as blocked:
            skipped[label] = (
                "a fetch is already running"
                if blocked.reason == "already_running"
                else "fetched within the last 10 minutes"
            )
            continue

        await dispatch_inventory_fetch(db, fetch)
        queued.append(label)

    if queued:
        output_text = f"Queued inventory fetch for: {', '.join(queued)}."
    elif configs:
        output_text = "No portal was due a fetch."
    else:
        output_text = "Skipped: no active permit portal configured."
    if skipped:
        output_text += " Skipped " + ", ".join(
            f"{label} ({why})" for label, why in skipped.items()
        )

    logger.info(
        "permit_inventory_sweep_dispatched",
        client_id=task.client_id,
        queued=len(queued),
        skipped=len(skipped),
        configs=len(configs),
    )

    return {
        "output_text": output_text,
        "output_data": {
            "status": "success",
            "queued": queued,
            "skipped": skipped,
            "configs": len(configs),
        },
    }


# Handler registry — maps ScheduledTaskType to async handler functions
async def _handle_daily_brief(db, task, _run):
    """One deterministic morning summary per carrier, or nothing at all.

    Nothing is the common case and the important one: a recurring message that
    arrives whether or not it has anything to say is one people stop opening,
    and the first morning it matters it has already become background.

    "Once per day" is structural rather than arithmetic. The schedule is
    ``daily`` at a wall-clock time, so the scheduler produces one run per day;
    the in-app row additionally carries ``brief:{client_id}:{date}``, so a
    redelivered Celery message or a re-queued run adds no second notification.

    Unlike the proactive-followup handler, this re-checks no settings flag at
    run time, and deliberately: the brief's on/off *is* the row's status, the
    one route that sets it is off the agent surface, and every write route that
    is on the agent surface refuses this task type. A flag in
    ``carrier.settings`` would be worse than redundant — the assistant can
    reach that block through its own tools, so the gate would be one the thing
    it gates could open.
    """
    from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services import daily_brief_service
    from sqlmodel import select

    client = await db.get(Client, task.client_id)
    if client is None:
        return _brief_skip("carrier_missing", "Carrier no longer exists.")

    # The last brief that actually reached somebody bounds the "new since"
    # sections, so a result is reported the morning after it lands rather than
    # every morning after — and a brief that failed to send does not take its
    # contents with it.
    since = await _last_delivered_run_at(db, task)
    brief = await daily_brief_service.build_daily_brief(db, carrier=client, since=since)

    if brief.is_empty:
        return _brief_skip(
            "nothing_outstanding",
            "Nothing outstanding for this carrier — no brief sent.",
        )

    # Refreshed from the live allow-list rather than trusted from the row: a
    # group disconnected since the last run must not still receive this, and a
    # group connected since must.
    group_ids = (
        await db.exec(
            select(BotAllowedGroup.telegram_group_id).where(
                BotAllowedGroup.client_id == task.client_id,
                BotAllowedGroup.is_active.is_(True),
            )
        )
    ).all()
    task.telegram_chat_ids = list(group_ids) or None
    db.add(task)

    brief_date = brief.brief_date.isoformat()
    return {
        "output_text": brief.render_text(),
        "output_data": {
            "brief_date": brief_date,
            "sections": {s.key: s.total for s in brief.sections},
        },
        # The #150 contract: carrier-scoped, so one user who works for two
        # carriers still gets both briefs.
        "notification_dedup_key": f"brief:{task.client_id}:{brief_date}",
    }


def _brief_skip(reason: str, text: str) -> dict:
    """A brief that decided not to send, and why.

    Not ``_skip``: that one stamps ``nudge_type: None``, which the
    proactive-followup handler reads back off past runs to compute its
    cooldowns. Borrowing it would put a foreign key on every brief run and
    invite somebody to read it as meaningful.
    """
    return {
        "output_text": text,
        "output_data": {"reason": reason},
        "skip_delivery": True,
    }


#: How many runs back the delivery ledger is read. The task is scheduled daily,
#: so this is about a month.
#:
#: Exhausting it is unlikely rather than impossible, which is why the function
#: below does not fall back to the caller's one-day window when it happens. A
#: run is usually undelivered because its brief was empty — nothing
#: outstanding, no screening back — and a month of those is a month with
#: nothing in it to have missed. But a run whose *delivery failed* records an
#: empty ledger too, and that is precisely the case this ledger exists to
#: protect: a delivery outage lasting longer than the bound would otherwise
#: collapse the window to one day and drop the intervening screening results
#: for good, which is the failure the design is built to prevent, just past the
#: edge of the window.
_BRIEF_LEDGER_LOOKBACK_RUNS = 30


async def _last_delivered_run_at(db, task):
    """When this automation last actually reached somebody.

    Keyed on the delivery ledger, not on run status, and that distinction is
    the whole point: a run that skipped delivery and a run whose delivery
    *failed* are both recorded ``success``. Advancing the window on either one
    would drop the content of a brief nobody received — the screenings it
    would have reported fall between two runs and are never mentioned again.
    The proactive-followup handler keys its cooldown on the same ledger for the
    same reason.

    ``None`` only when this task has never run, which the caller reads as "look
    back a day" rather than "look back forever" — the right window for a first
    brief.

    When there are runs but none of them delivered, the **oldest run in view**
    is returned instead. That is the difference between reporting a month of
    screenings after a month-long delivery outage and silently reporting one
    day of them: falling back to the caller's default here would drop exactly
    the content the ledger exists to preserve. The window it produces is
    conservative — it may re-report something already delivered — and that is
    the correct direction to err for a summary nobody has received.

    ``started_at`` rather than ``finished_at``: the window reaches back to when
    that brief began looking, or anything that landed while it ran falls
    between the two and is never reported.
    """
    from fleetmule_core.models.scheduled_task import ScheduledTaskRun
    from sqlmodel import col, select

    # Ordered by ``created_at`` because ``started_at`` is null on a run that
    # has not begun, and a nullable sort key orders those differently on the
    # two dialects. ``created_at`` is stamped on insert and is also the
    # fallback below, so both agree on which run is newest.
    result = await db.exec(
        select(
            ScheduledTaskRun.started_at,
            ScheduledTaskRun.created_at,
            ScheduledTaskRun.delivered_channels,
        )
        .where(ScheduledTaskRun.scheduled_task_id == task.id)
        .order_by(col(ScheduledTaskRun.created_at).desc())
        .limit(_BRIEF_LEDGER_LOOKBACK_RUNS)
    )
    rows = list(result.all())
    for started_at, created_at, delivered in rows:
        if not delivered:
            continue
        # Normalised before it leaves: SQLite hands back a naive datetime where
        # PostgreSQL hands back an aware one, and this value becomes a window
        # boundary compared in Python, where the two raise rather than merely
        # disagree.
        return _ensure_utc(started_at or created_at)

    if not rows:
        return None

    # Nothing in view was delivered. The rows are newest-first, so the last one
    # is the oldest run this lookback can see — the furthest back the window
    # can honestly reach. See the constant above.
    oldest_started_at, oldest_created_at, _ = rows[-1]
    return _ensure_utc(oldest_started_at or oldest_created_at)


async def _handle_compliance_reminder(db, task, _run):
    """One carrier's reminder about one compliance obligation.

    The row names a preset in ``constants/compliance_reminders``; everything
    about *when* this fires and *what* it says comes from there, so the handler
    is a lookup, a sweep and a result.

    Reads the lead time off the row rather than the preset. The preset carries
    the shipped default and the row carries what the carrier chose on the setup
    page, so using the preset here would leave that field silently doing
    nothing — the same reason the scheduling helpers take a task.
    """
    from fleetmule_core.constants.compliance_reminders import BY_ID
    from fleetmule_core.schemas.compliance_reminder import ComplianceReminderConfig
    from pydantic import ValidationError

    from src.services.compliance_reminder_sweep import build_reminder

    try:
        config = ComplianceReminderConfig.model_validate(task.config or {})
    except ValidationError as exc:
        # A row whose config no longer names a shipped preset — a preset
        # retired from the catalog, or a hand-edited row. Raising is right:
        # the run records a failure somebody can see, where returning a skip
        # would leave a reminder that quietly never sends again.
        raise ValueError(
            f"compliance_reminder task {task.id} has an unusable config: {exc}"
        ) from exc

    preset = BY_ID[config.preset_id]
    lead_days = config.lead_days if config.lead_days is not None else preset.lead_days

    return await build_reminder(
        db,
        preset=preset,
        client_id=task.client_id,
        lead_days=lead_days,
        now=datetime.now(UTC),
    )


AUTOMATION_HANDLERS = {
    ScheduledTaskType.compliance_scan: _handle_compliance_scan,
    ScheduledTaskType.fmcsa_auto_sync: _handle_fmcsa_auto_sync,
    ScheduledTaskType.inactive_candidate_followup: _handle_inactive_candidate_followup,
    ScheduledTaskType.weekly_kpi_report: _handle_weekly_kpi_report,
    ScheduledTaskType.document_ai_backfill: _handle_document_ai_backfill,
    ScheduledTaskType.proactive_followup: _handle_proactive_followup,
    ScheduledTaskType.permit_inventory_fetch: _handle_permit_inventory_fetch,
    ScheduledTaskType.daily_brief: _handle_daily_brief,
}

# Registered only when this deploy's fleetmule-core carries the type. The
# member arrives in a release later than the pin, and a dict key naming it
# unconditionally is an AttributeError at import — which would take down every
# automation, not just this one. The registry doubles as this app's declaration
# of what it can run, so at the old pin core correctly seeds no reminder rows.
_COMPLIANCE_REMINDER_TYPE = getattr(ScheduledTaskType, "compliance_reminder", None)
if _COMPLIANCE_REMINDER_TYPE is not None:
    AUTOMATION_HANDLERS[_COMPLIANCE_REMINDER_TYPE] = _handle_compliance_reminder
