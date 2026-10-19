import ssl

from celery import Celery
from celery.schedules import crontab
from celery.signals import (  # noqa: F401 — used by decorators
    beat_init,
    setup_logging,
    task_failure,
    worker_process_init,
    worker_process_shutdown,
    worker_shutdown,
)

from src.api.agent_action import AGENT_ACTIONS_IN_CORE, AGENT_DIGEST_IN_CORE
from src.settings import settings
from src.telemetry import (
    BEAT_SERVICE,
    flush_telemetry,
    init_telemetry,
    worker_service_name,
)

app = Celery("fleetmule")

app.conf.update(
    broker_url=settings.REDIS_URL,
    result_backend=settings.REDIS_URL,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_time_limit=300,
    task_soft_time_limit=240,
    worker_max_tasks_per_child=100,
    # Store task args/kwargs in the result backend so the API can verify
    # that a task belongs to the requesting carrier (see get_permit_task_status).
    result_extended=True,
    # Fail fast when Redis is down. The defaults retry the publish and the
    # result-backend reconnect for ~30s ("Connection to Redis lost" x20), which
    # parks a thread per enqueue. Post-save dispatches run off the request path
    # (``utils/broker_dispatch``) but still should not pile up behind a dead
    # broker; the beat sweeps back-stop anything dropped here.
    broker_transport_options={"socket_connect_timeout": 3},
    task_publish_retry_policy={
        "max_retries": 2,
        "interval_start": 0,
        "interval_step": 0.2,
        "interval_max": 0.5,
    },
    result_backend_transport_options={
        "socket_connect_timeout": 3,
        "retry_policy": {
            "max_retries": 2,
            "interval_start": 0,
            "interval_step": 0.2,
            "interval_max": 0.5,
        },
    },
)

if settings.REDIS_URL and settings.REDIS_URL.startswith("rediss://"):
    ssl_options = {"ssl_cert_reqs": ssl.CERT_NONE}
    app.conf.update(
        broker_use_ssl=ssl_options,
        redis_backend_use_ssl=ssl_options,
    )

app.conf.beat_schedule = {
    "poll-due-scheduled-tasks": {
        "task": "src.workers.tasks.scheduler.poll_due_tasks",
        "schedule": 60.0,
    },
    "relay-domain-events": {
        # Drain the domain-event outbox: fleetmule-core writes a row inside the
        # transaction that made something happen, and this is what carries it
        # onward. 15s because the latency here is the latency of every
        # event-driven reaction the platform has — it sits in front of the
        # agent runs, not beside them.
        #
        # A float rather than a crontab is right at this interval: beat keeps
        # its clock in an ephemeral schedule file, so a deploy restarts the
        # countdown and costs one cycle. At 15 seconds that is nothing; the
        # rule about wall clocks applies to the daily jobs further down.
        "task": "src.workers.tasks.domain_event_relay.relay_domain_events",
        "schedule": 15.0,
    },
    "reap-zombie-automation-runs": {
        # Reset runs stuck in `running` longer than the hard time_limit.
        # Handles the case where a worker was SIGKILL'd before it could write
        # status=failed (e.g. ECS rolling deploy or OOM kill).
        "task": "src.workers.tasks.automation_runner.reap_zombie_runs",
        "schedule": 300.0,  # every 5 minutes
    },
    "sweep-stale-pending-automation-runs": {
        # Close `pending` runs nothing will ever execute (publish failed,
        # message lost in an outage). The zombie reaper above only sees
        # `running`. Same default queue, same reason (P4R-08).
        "task": "src.workers.tasks.automation_runner.sweep_stale_pending_runs",
        "schedule": 300.0,  # every 5 minutes
    },
    "process-pev-retries": {
        "task": "src.workers.tasks.pev_retry.process_pev_retries",
        "schedule": 300.0,  # every 5 minutes
    },
    "sweep-agent-work": {
        # Reconcile agent-created work with the reasons behind it. The
        # post-save path keeps it current minute to minute; this is the safety
        # net that closes work whose reason cleared through a path that did not
        # say so, and that drains what a first enable capped. Daily is enough
        # for both — it is not how the work gets created in the first place.
        #
        # ``crontab`` rather than a raw 86400.0, and the distinction only bites
        # at this interval. Beat keeps ``last_run_at`` in ``celerybeat-schedule``
        # in the container CWD (see Dockerfile), which is ephemeral per ECS
        # task — so every deploy restarts the countdown, and a service that
        # deploys more than once a day would never reach a 24h interval at all.
        # The other float entries here are all ≤6h, where losing the clock costs
        # one cycle; here it costs every cycle. It matters more than usual
        # because this is the safety net: silently never running is the failure
        # that hides the failures it exists to catch.
        "task": "src.workers.tasks.agent_work_sweep.sweep_agent_work",
        "schedule": crontab(hour=7, minute=30),
    },
    "prune-domain-events": {
        # Retention for domain_events and event-triggered runs (P4R-12). A
        # ``crontab`` for the reason given above: a 24h float restarts its
        # countdown with every deploy. Default queue - DB-only batched deletes.
        "task": "src.workers.tasks.domain_event_relay.prune_domain_events",
        "schedule": crontab(hour=3, minute=40),
    },
    "scan-permit-renewals-daily": {
        "task": "src.workers.tasks.permit_renewal.scan_and_process_renewals",
        "schedule": crontab(hour=6, minute=0),  # Run daily at 6 AM UTC
    },
    "poll-permit-sync": {
        "task": "src.workers.tasks.permit_poll.poll_permit_sync",
        "schedule": 3600.0,  # every 60 minutes
    },
    "process-permit-retries": {
        # Dispatch permit requests operators asked us to retry after the state
        # portal failed on them. 2 min so a retry fires close to the "in 30
        # minutes" the failure modal promised, rather than up to 5 late.
        "task": "src.workers.tasks.permit_retry.process_permit_retries",
        "schedule": 120.0,
    },
    "sweep-mcp-uploads": {
        # Delete files MCP clients staged for an upload tool and never filed,
        # once their one-hour link has expired. Hourly, so a deploy resetting
        # the countdown delays the cleanup by one pass.
        "task": "src.workers.tasks.mcp_uploads.sweep_mcp_uploads",
        "schedule": 3600.0,
    },
    "sweep-document-exports": {
        # Delete export zips past their download window. Hourly against a 24h
        # retention, so a deploy resetting the countdown costs one pass.
        "task": "src.workers.tasks.document_export.sweep_document_exports",
        "schedule": 3600.0,
    },
    "sweep-stale-hut-requests": {
        # Fail NY OSCAR fetches still waiting for the vehicle-list CSV email past
        # the timeout (OSCAR never emailed it). 30 min is well below the default
        # timeout, so a timed-out job flips to `failed` promptly.
        "task": "src.workers.tasks.permit_sync.sweep_stale_hut_requests",
        "schedule": 1800.0,  # every 30 minutes
    },
    "sweep-stale-inventory-fetches": {
        # Close "fetch inventory" runs no worker is executing any more (revoked
        # while queued, or the browser worker died mid-run). Without this they
        # sit "Queued…"/"in progress" forever and 409 every later fetch for that
        # portal. 5 min matches the zombie-run reaper above.
        "task": "src.workers.tasks.permit_sync.sweep_stale_inventory_fetches",
        "schedule": 300.0,  # every 5 minutes
    },
    "sweep-stale-permit-runs": {
        # Close permit-acquisition runs no worker is executing any more. Every
        # reader already applies the same freshness cutoffs, so this is about
        # the stored record being true rather than about unblocking anything —
        # which is why the interval is not tied to either cutoff and can stay
        # short enough that a row is rarely stale for long.
        "task": "src.workers.tasks.permit_sync.sweep_stale_permit_runs",
        "schedule": 600.0,  # every 10 minutes
    },
    "poll-safety-event-sync": {
        # Skips integrations with a registered Samsara webhook — those get
        # safety events via POST /webhooks/samsara/{token} instead. This
        # poll is the delivery path only for integrations that haven't (or
        # can't) register a webhook.
        "task": "src.workers.tasks.safety_event_poll.poll_safety_event_sync",
        "schedule": 1800.0,  # every 30 minutes
    },
    "poll-samsara-maintenance": {
        # Driver auto-match + Samsara safety-score sync. Runs for every
        # active Samsara integration regardless of webhook status — Samsara
        # has no webhook for driver-roster or score changes, so this is the
        # only delivery path for that data. Much slower than the safety-event
        # cadence above: roster/score data doesn't need near-real-time
        # freshness the way a new safety event does.
        "task": "src.workers.tasks.samsara_maintenance_sync.poll_samsara_maintenance",
        "schedule": 6 * 60 * 60.0,  # every 6 hours
    },
    "finalize-monthly-safety-scores": {
        # Freeze prior-month snapshots and (Samsara) refresh the open-month
        # MTD snapshot. Live scores stay on the 30-minute beat so we do not
        # double a sequential per-driver GET on that path.
        "task": "src.workers.tasks.safety_score_finalize.poll_finalize_monthly_scores",
        "schedule": crontab(hour=4, minute=15),  # daily 04:15 UTC
    },
    "poll-imap-inboxes": {
        # Read incoming email for custom inboxes straight from their IMAP
        # server. 2 min keeps inbound mail near-real-time without hammering
        # provider login rate limits.
        "task": "src.workers.tasks.uc_imap_poll.poll_imap_inboxes",
        "schedule": 120.0,
    },
    "renew-ringcentral-subscriptions": {
        "task": "src.workers.tasks.uc_ringcentral_subscriptions.renew_ringcentral_subscriptions",
        # Every 6 hours — RC subscriptions max at 7 days and we renew
        # anything with <24h left, so 4 chances to recover from a failure
        # before any inbox goes silent.
        "schedule": 6 * 60 * 60.0,
    },
    "poll-datatruck-sync": {
        "task": "src.workers.tasks.datatruck_poll.poll_datatruck_sync",
        "schedule": 1800.0,  # every 30 minutes
    },
    "poll-quickmanage-sync": {
        "task": "src.workers.tasks.quickmanage_poll.poll_quickmanage_sync",
        "schedule": 1800.0,  # every 30 minutes
    },
    "poll-motive-driver-sync": {
        "task": "src.workers.tasks.motive_driver_sync.poll_motive_driver_sync",
        "schedule": crontab(hour=3, minute=30),  # Run daily at 3:30 AM UTC
    },
    "sweep-motive-webhook-events": {
        "task": "src.workers.tasks.motive_retention.sweep_motive_webhook_events",
        "schedule": crontab(hour=4, minute=30),  # Run daily at 4:30 AM UTC
    },
    "nightly-driver-score-recompute": {
        "task": "src.workers.tasks.driver_scoring_sync.nightly_recompute_driver_scores",
        "schedule": crontab(hour=2, minute=0),  # Run daily at 2:00 AM UTC
    },
    "scan-delinquency-daily": {
        "task": "src.workers.tasks.delinquency_scan.scan_delinquency",
        "schedule": crontab(hour=7, minute=0),  # Run daily at 7:00 AM UTC
    },
    "reconcile-pending-topups": {
        # Top-ups left pending by a request that died or lost Stripe mid-charge:
        # credit the ones Stripe did charge, fail the rest. Cheap when there is
        # nothing pending (one indexed query, no Stripe call).
        "task": "billing.reconcile_pending_topups",
        "schedule": crontab(minute="*/5"),
    },
    "scan-subscriptions-daily": {
        "task": "src.workers.tasks.subscription_scan.scan_subscriptions",
        "schedule": crontab(hour=7, minute=30),  # Run daily at 7:30 AM UTC
    },
    "scan-subscription-chase-daily": {
        # Chase owners using the platform with no subscription and no free-use
        # window.  Beat runs on UTC (see `timezone` above), so 10:00 UTC is
        # 2:00 AM PST — and 3:00 AM PDT while the US is on daylight time.
        "task": "src.workers.tasks.subscription_chase.scan_subscription_chase",
        "schedule": crontab(hour=10, minute=0),
    },
    "sync-quest-sites-daily": {
        # US off-hours (05:15 UTC ≈ late evening / early morning US). Quest
        # FullRetrieve must not run in US business hours — do not "fix" this
        # into daytime UTC. Empty cache → FullRetrieve, else UpdateRetrieve.
        # Logs: quest_sites_daily_sync_succeeded / _failed / _skipped_*.
        "task": "src.workers.tasks.quest_sites.sync_quest_sites_daily",
        "schedule": crontab(hour=5, minute=15),
    },
    "sync-quest-sites-full-monthly": {
        # Monthly FullRetrieve on the 1st at 04:00 UTC (US off-hours) for
        # catalog drift. Shares a Redis lock with the daily task.
        "task": "src.workers.tasks.quest_sites.sync_quest_sites_full_monthly",
        "schedule": crontab(hour=4, minute=0, day_of_month=1),
    },
    "scan-chains-chase-daily": {
        # Winter-chain reminders. 15:00 UTC = 7:00 AM PST / 9:00 AM CST during
        # chain season (Nov-Mar), so the driver SMS lands in the working day
        # rather than overnight — and an hour later on either side of DST. Beat
        # runs on UTC (see `timezone` above) — the per-carrier "weekly on
        # Monday" choice is evaluated against this UTC weekday.
        # No-op unless a carrier enabled Winter Chains in its settings.
        "task": "src.workers.tasks.chains_chase.scan_chains_chase",
        "schedule": crontab(hour=15, minute=0),
    },
    "prompt-evolution-daily-pass": {
        # Analyses Molly turn telemetry, files bug candidates, and drafts
        # prompt-improvement PRs. No-ops unless the GitHub App credentials
        # are configured (APP_PROMPT_EVOLUTION__*).
        "task": "src.workers.tasks.prompt_evolution_pass.run_prompt_evolution_pass",
        "schedule": crontab(hour=9, minute=15),  # after the nightly batch jobs
    },
    # Molly Autopilot: catch claims drifting toward their response deadline.
    # Hourly rather than daily because the escalation window is measured in
    # hours — a daily pass would let a claim sit for most of its final day.
    # The per-carrier repeat interval keeps it from re-alerting every hour.
    "sweep-claim-deadlines-hourly": {
        "task": "src.workers.tasks.autopilot.sweep_claim_deadlines",
        "schedule": 3600.0,
    },
    # StarPoint MVR has no webhook — this poll *is* the completion path.
    # Every 10 minutes: recon §1 says most states resolve instantly and a
    # few are queued, so the first two hours (the task's own backoff, not
    # this schedule) carry almost every completion. A float rather than a
    # crontab: at 10 minutes, a deploy restarting beat's ephemeral clock
    # costs one cycle, which is nothing — the wall-clock rule is for the
    # daily jobs.
    "poll-starpoint-mvr-orders": {
        "task": "src.workers.tasks.starpoint_mvr_poll.poll_starpoint_mvr_orders",
        "schedule": 600.0,
    },
    # AccuSource drug tests finish by webhook; this catches the ones whose
    # final webhook never landed. Each order is read at most hourly (the
    # task's own spacing), so a pass every 30 minutes is cheap.
    "poll-accusource-drug-orders": {
        "task": "src.workers.tasks.accusource_drug_poll.poll_accusource_drug_orders",
        "schedule": 1800.0,
    },
}

# The Clearinghouse consent poll drives a Login.gov browser login every run.
# It is gated OFF by default (see CLEARINGHOUSE_CONSENT_POLL_ENABLED): repeated
# failed logins from the datacenter IP (reCAPTCHA-blocked) put the Login.gov
# account into a multi-week lockout. Only schedule it when explicitly enabled.
if settings.CLEARINGHOUSE_CONSENT_POLL_ENABLED:
    app.conf.beat_schedule["poll-clearinghouse-consents"] = {
        "task": "src.workers.tasks.clearinghouse_consent_poll.poll_clearinghouse_consents",
        "schedule": 480.0,  # every 8 minutes
    }

# Permit portal synthetic health checks (R2) — exercises each live state
# permit portal read-only using a real verified carrier credential. Gated
# off by default so shipping this is a no-op: no beat entry, no checks, no
# alerts. See `PERMIT_HEALTH_CHECK_ENABLED` in src/settings/third_party.py.
if settings.PERMIT_HEALTH_CHECK_ENABLED:
    app.conf.beat_schedule["run-permit-health-checks"] = {
        "task": "src.workers.tasks.permit_health.run_permit_health_checks",
        # Deliberately offset from the top-of-hour poll-permit-sync job.
        "schedule": crontab(minute=20, hour="*/6"),
    }

# Agent actions: expiring proposals nobody decided, and running the approved
# ones that should be running. Every minute because the interactive proposals
# they expire last five. Only once the pinned fleetmule-core carries the table.
if AGENT_ACTIONS_IN_CORE:
    app.conf.beat_schedule["expire-agent-actions"] = {
        "task": "src.workers.tasks.agent_actions.expire_agent_actions",
        "schedule": 60.0,
    }
    app.conf.beat_schedule["run-due-agent-actions"] = {
        "task": "src.workers.tasks.agent_actions.run_due_agent_actions",
        "schedule": 60.0,
    }

# Molly's digests: hourly, because each person's hour is local and the zones
# are many, at minute five to stay clear of the jobs on the hour. Wall-clock, so
# a deploy never resets the countdown. Only once the pinned fleetmule-core
# carries the digest.
if AGENT_DIGEST_IN_CORE:
    app.conf.beat_schedule["send-agent-digests"] = {
        "task": "src.workers.tasks.agent_digests.send_agent_digests",
        "schedule": crontab(minute=5),
    }

app.conf.include = [
    "src.workers.tasks.scheduler",
    "src.workers.tasks.automation_runner",
    # Domain-event outbox relay (DB-only; deliberately on the default queue —
    # it is what wakes the agent workers, so it must not queue behind them)
    "src.workers.tasks.domain_event_relay",
    # Deterministic event handlers. Also the default queue, and for the same
    # reason: they are milliseconds of DB work, and behind a queue busy with
    # multi-minute triage runs the task about a blocked candidate would arrive
    # late for nothing.
    "src.workers.tasks.event_handler_runner",
    # The LLM path for event-driven runs. Routed to the agent queue by
    # AGENT_TASK_GLOBS below — a multi-minute model run, unlike its
    # deterministic sibling above.
    "src.workers.tasks.event_agent_runner",
    "src.workers.tasks.agent_runner",
    # Molly's digests. The hourly pass is DB work and stays on the default
    # queue; only the optional rewrite is a model call, on the agent queue.
    "src.workers.tasks.agent_digests",
    "src.workers.tasks.agent_actions",
    "src.workers.tasks.overlay_ai_detect",
    "src.workers.tasks.pev_retry",
    "src.workers.tasks.clearinghouse_consent_poll",
    "src.workers.tasks.clearinghouse_browser",
    "src.workers.tasks.permit_automation",
    "src.workers.tasks.irp_extraction",
    "src.workers.tasks.cdl_extraction",
    # National Registry check of a read medical card; default queue.
    "src.workers.tasks.examiner_verification",
    "src.workers.tasks.permit_renewal",
    "src.workers.tasks.permit_sync",
    "src.workers.tasks.permit_poll",
    "src.workers.tasks.permit_retry",
    "src.workers.tasks.permit_health",
    # UnifiedChat async task handlers
    "src.workers.tasks.uc_calls",
    "src.workers.tasks.uc_conversations",
    "src.workers.tasks.uc_email",
    "src.workers.tasks.uc_imap_poll",
    "src.workers.tasks.uc_ringcentral_subscriptions",
    "src.workers.tasks.uc_sms",
    "src.workers.tasks.uc_telegram",
    #
    "src.workers.tasks.autopilot",
    # Notification dispatch (email, Telegram, automation rules)
    "src.workers.tasks.notification_dispatch",
    # Security notices to an account's owner, queued by fleetmule-core
    "src.workers.tasks.account_notices",
    # Carrier document export zips (built on request, swept hourly)
    "src.workers.tasks.document_export",
    # Files staged by MCP clients for upload tools (swept hourly)
    "src.workers.tasks.mcp_uploads",
    # Deferred post-save work triggered by driver updates
    "src.workers.tasks.agent_work_sweep",
    "src.workers.tasks.driver_post_save",
    # AI screening review (CDL, MVR, PSP, Clearinghouse)
    "src.workers.tasks.screening_ai_review",
    # Telematics safety event sync
    "src.workers.tasks.safety_event_sync",
    "src.workers.tasks.safety_event_poll",
    # Telematics safety event sync — triggered by Samsara webhook notifications
    "src.workers.tasks.safety_event_webhook",
    # Samsara driver auto-match + safety-score sync (runs independently of
    # whether safety events themselves arrive via poll or webhook)
    "src.workers.tasks.samsara_maintenance_sync",
    "src.workers.tasks.safety_score_finalize",
    # Safety event video delivery (separate task — slow network-bound downloads)
    "src.workers.tasks.safety_event_video_dispatch",
    "src.workers.tasks.motive_safety_event",
    "src.workers.tasks.motive_driver_sync",
    "src.workers.tasks.motive_retention",
    # Datatruck TMS fleet sync (trucks, trailers, drivers)
    "src.workers.tasks.datatruck_sync",
    "src.workers.tasks.datatruck_poll",
    # QuickManage TMS fleet sync (trucks, trailers, drivers)
    "src.workers.tasks.quickmanage_sync",
    "src.workers.tasks.quickmanage_poll",
    # Driver composite score recompute (nightly batch + on-demand single-driver)
    "src.workers.tasks.driver_scoring_sync",
    # CarrierOK SMS snapshot refresh (lazy, per-DOT; never a fleet sweep)
    "src.workers.tasks.carrierok_sms_refresh",
    # Billing — topup receipt PDF generation + email
    "src.workers.tasks.topup_receipt",
    # Billing — settle top-ups whose charge outcome was never learned
    "src.workers.tasks.topup_reconcile",
    # Billing — daily delinquency-flow scan
    "src.workers.tasks.delinquency_scan",
    # Billing — daily subscription scan (scheduled auto-upgrades + advance notice)
    "src.workers.tasks.subscription_scan",
    # Billing — daily chase of owners using the platform without a subscription
    "src.workers.tasks.subscription_chase",
    "src.workers.tasks.quest_sites",
    # Fleet — daily seasonal winter-chain chase (team summary + driver nudge)
    "src.workers.tasks.chains_chase",
    # Fleet — read a driver's reply to an on-demand winter-chain question
    "src.workers.tasks.chains_outreach",
    # Prompt evolution — daily telemetry analysis + proposal drafting
    "src.workers.tasks.prompt_evolution_pass",
    # StarPoint MVR polling — pure httpx, no browser, so it stays on the
    # default queue (never permits/clearinghouse — see the module docstring).
    "src.workers.tasks.starpoint_mvr_poll",
    # AccuSource drug-test backstop for missed webhooks — httpx + DB only.
    "src.workers.tasks.accusource_drug_poll",
]

# Task-name globs whose work runs the agent stack. Kept as a named tuple rather
# than inline entries so the set is enumerable: the guard that matters here is
# what must stay *out* of it (see the automation_runner note below), and that is
# only testable if the membership is something a test can read.
AGENT_TASK_GLOBS = (
    "src.workers.tasks.agent_runner.*",
    "src.workers.tasks.event_agent_runner.*",
    "src.workers.tasks.autopilot.*",
    "src.workers.tasks.agent_actions.*",
    "src.workers.tasks.agent_digests.*",
)

# Exact task names inside those globs that must NOT follow them, routed back to
# the default queue.
#
# This beats the glob structurally, not positionally: Celery's ``MapRoute`` keeps
# keys containing ``*`` in a separate ordered mapping and looks the plain name up
# first, so an exception works wherever it sits in the dict. (Order does decide
# between two *globs* that both match — the permit entries below rely on that.)
#
# sweep_claim_deadlines is DB-only (SQL plus notifications, no classifier) and
# beat-scheduled hourly against claim response deadlines. Behind a queue busy
# with multi-minute triage runs it is the pass that silently arrives late, and
# what it protects is measured in hours. Same shape as the permit sweepers and
# the permit-health orchestrator below.
AGENT_QUEUE_EXCEPTIONS = (
    "src.workers.tasks.autopilot.sweep_claim_deadlines",
    "src.workers.tasks.agent_actions.expire_agent_actions",
    "src.workers.tasks.agent_actions.run_due_agent_actions",
    # The digest's hourly pass reads and notifies and calls no model; behind a
    # queue busy with agent runs, people's mornings would arrive at lunch.
    "src.workers.tasks.agent_digests.send_agent_digests",
)

app.conf.task_routes = {
    # The permit sweepers are DB-only and exist to clean up after a browser
    # worker that is wedged, dead, or an hour deep in a single fetch — exactly
    # when the `permits` queue (served by one `--pool=solo` worker shared with
    # `clearinghouse`) is not draining. Keep them on the default queue so they
    # still run then — a sweep routed onto `permits` cannot run in precisely
    # the scenario it exists for. Exact task names take precedence over the
    # glob below.
    "src.workers.tasks.permit_sync.sweep_stale_inventory_fetches": {"queue": "celery"},
    "src.workers.tasks.permit_sync.sweep_stale_hut_requests": {"queue": "celery"},
    "src.workers.tasks.permit_sync.sweep_stale_permit_runs": {"queue": "celery"},
    "src.workers.tasks.clearinghouse_browser.*": {"queue": "clearinghouse"},
    "src.workers.tasks.clearinghouse_consent_poll.*": {"queue": "clearinghouse"},
    "src.workers.tasks.permit_automation.*": {"queue": "permits"},
    "src.workers.tasks.irp_extraction.*": {"queue": "permits"},
    "src.workers.tasks.permit_renewal.*": {"queue": "permits"},
    "src.workers.tasks.permit_sync.*": {"queue": "permits"},
    "src.workers.tasks.permit_poll.*": {"queue": "permits"},
    # The health-check orchestrator is DB-only (it enqueues per-portal work,
    # it never touches a portal itself) and must still run when the
    # `permits` queue's solo-pool browser worker is wedged or dead — same
    # reasoning as the two sweepers above. Exact name wins over the glob.
    "src.workers.tasks.permit_health.run_permit_health_checks": {"queue": "celery"},
    "src.workers.tasks.permit_health.*": {"queue": "permits"},
    # Agent work goes to its own queue. A cron_agent run may hold a worker for
    # 1800s (see execute_cron_agent's time_limit); the default queue runs at
    # concurrency=2 and also carries poll_due_tasks every 60s, so two agent
    # runs are enough to stop every timed job on the platform until they
    # finish. AGENT_QUEUE_NAME defaults to the default queue so this is inert
    # until a worker consuming "agents" exists — see the setting's comment.
    #
    # autopilot.* is listed before the module exists (it arrives with the
    # Autopilot executors PR). A glob matching nothing is inert, and having it
    # here means Autopilot cannot silently land on the default queue if that
    # PR is rebased without its own routing line — which is the failure this
    # queue exists to prevent, arriving through the back door.
    #
    # automation_runner.* is deliberately NOT here. It carries reap_zombie_runs,
    # a DB-only beat job that resets runs whose worker was SIGKILLed — including
    # agent runs, which share scheduled_task_runs (execute_cron_agent's docstring
    # relies on exactly this). A reaper routed onto the queue whose workers it
    # cleans up after cannot run when it is most needed. Same reasoning as the
    # permit sweepers above.
    **{name: {"queue": "celery"} for name in AGENT_QUEUE_EXCEPTIONS},
    **{glob: {"queue": settings.AGENT_QUEUE_NAME} for glob in AGENT_TASK_GLOBS},
}


# Warn at worker start when AGENT_QUEUE_NAME names a queue nobody consumes (P4R-14).
from src.workers import agent_queue_guard  # noqa: E402

agent_queue_guard.register(app)


@setup_logging.connect
def configure_celery_logging(**_kwargs):
    """Own logging config in the worker, taking it away from Celery.

    Connecting *any* receiver to ``setup_logging`` disables Celery's built-in
    logging setup, which otherwise hijacks the root logger (``worker_hijack_
    root_logger`` defaults to True) and clobbers our handlers — so structlog
    records, now routed through stdlib via ``setup_global_logging``, would land
    on Celery's handler and silently vanish.

    This also fixes the locals leak: the worker never ran ``setup_global_logging``
    before (only the API does, via the FastAPI lifespan), so structlog fell back
    to its default config — a ``PrintLogger`` plus a rich traceback formatter
    with ``show_locals=True``. That printed straight to stdout (so logs showed)
    but dumped every frame's locals on ``logger.exception()``, leaking the full
    LLM prompt/transcript, message bodies, and PII. Our config uses a plain,
    locals-free traceback renderer.

    Runs once in the main worker process before forking; children inherit it.
    """
    from src.utils.logging import setup_global_logging

    setup_global_logging()


@worker_process_init.connect
def init_worker_logging(**_kwargs):
    """Re-apply logging in each worker process and silence noisy loggers.

    Re-running ``setup_global_logging`` covers the ``spawn`` pool (which does not
    inherit the parent's config); it is a harmless no-op-equivalent under
    ``fork``.
    """
    import logging

    from src.utils.logging import setup_global_logging

    setup_global_logging()

    # Extra hardening (kept even when setup_global_logging's DEBUG-only silencing
    # is off): never let httpx/httpcore log request URLs that carry bot tokens.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Telemetry goes last, in this same handler (PAI-B6): configure_observability
    # attaches a root-logger handler that ``setup_global_logging`` above would
    # drop if it ran after, and one handler makes the order structural rather
    # than a matter of signal connection order.  Per child, never in the parent
    # (the exporter thread must live in the exporting process); the solo pool
    # sends this signal too.  Logfire is configured eagerly here even though the
    # *agents* config stays lazy (see ``agent_support``): this costs one SDK
    # configure and no model/DB work, and it is what gives every task - not just
    # the five agent ones - a span.  No-op unless APP_LOGFIRE_ENABLED.
    init_telemetry(worker_service_name(app))


@worker_process_init.connect
def init_worker_compliance_channel(**_kwargs):
    """Let workers send compliance mail through a carrier's own inbox.

    PEV retries and scheduled sends run here, not in the API process, and core
    resolves the sender through a registry that each process must populate for
    itself. Without this a retry would silently fall back to the shared global
    mailbox even for a carrier that has its own inbox — a different From address
    than the original attempt, and a reply that never reaches their channel.
    """
    if not settings.UNIFIEDCHAT_ENABLED:
        return

    from src.services.unifiedchat_service import (
        compliance_channel,
        driver_outreach_channel,
    )

    compliance_channel.register()
    # Molly's scheduled runs execute here, and they can start a chain outreach.
    driver_outreach_channel.register()


@worker_process_shutdown.connect
def flush_worker_telemetry(**_kwargs):
    """Flush buffered spans before a child exits (``max_tasks_per_child``)."""
    flush_telemetry()


@worker_shutdown.connect
def flush_worker_telemetry_on_shutdown(**_kwargs):
    """Solo/threads pools have no child process, so flush on worker shutdown."""
    flush_telemetry()


@task_failure.connect
def flush_telemetry_on_task_failure(**_kwargs):
    """Flush after a failed task, ``SoftTimeLimitExceeded`` included.

    The hard limit (``task_time_limit``) SIGKILLs the child with no chance to
    run anything, so the soft-limit failure is the last point spans can leave.
    A task that catches the soft limit itself does not reach here; the
    ``worker_process_shutdown`` flush covers it at recycle.
    """
    flush_telemetry(timeout_millis=2000)


@beat_init.connect
def init_beat_telemetry(**_kwargs):
    """Beat publishes the scheduled tasks; instrument it so the worker's task
    span is a child of beat's ``apply_async`` span."""
    init_telemetry(BEAT_SERVICE)
