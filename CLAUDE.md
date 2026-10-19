# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is Fleetmule?

AI-powered safety and compliance platform for trucking/transportation. Manages driver hiring pipelines, DOT compliance monitoring, fleet maintenance, document management, and multi-tenant carrier operations. FastAPI async backend with PostgreSQL/SQLite, SQLModel ORM (Active Record pattern), JWT + Google OAuth auth, and granular RBAC.

Key integrations: Checkr (background checks), FMCSA (compliance), Twilio (SMS), Resend (email), AWS S3 (documents), Pydantic-AI/Gemini (AI agents).

## Commands

```bash
uv sync                                          # Install dependencies (needs SSH agent — see below)
uvicorn src.main:app --reload                    # Dev server (auto-reload)
docker compose up                                # API + Redis + Celery worker/beat
pytest tests/                                     # All tests
pytest tests/unit/ tests/integration/ tests/e2e/ # By layer
pytest tests/integration/test_clients.py::TestClientsListEndpoint  # Single class
pytest -v --cov=src tests/                       # Verbose + coverage
ruff check src/ && ruff format src/              # Lint + format
alembic revision --autogenerate -m "description" # New migration (runs against fleetmule-core/alembic/)
alembic upgrade head                             # Apply migrations
```

### SSH prerequisite

`uv sync` fetches two private git packages (`fleetmule-agents`, `fleetmule-core`) over SSH. Before running it you need `ssh-agent` running with a key that has read access to `fleetmule/fleetmule-agents` and `fleetmule/fleetmule-core`. See `README.md` for the full setup.

### Celery

Workers live in `src/workers/` (app in `src/workers/celery_app.py`). Docker compose brings up `worker` (tasks) and `beat` (scheduler) alongside `api` + `redis`. A task module only registers if it is listed in `app.conf.include` — there is no autodiscovery.

Three task modules run the Molly orchestrator unattended, and all bootstrap it through `src/workers/agent_support.py` (workers never run the FastAPI lifespan, so agents are configured lazily on first use):

- `tasks/agent_runner.py` — scheduled `cron_agent` automations, tracked in `scheduled_task_runs`.
- `tasks/event_agent_runner.py` — the LLM event trigger, tracked in the same table.
- `tasks/agent_digests.py::polish_agent_digest` — the optional digest rewrite (one tool-less model call).

There is no background-job worker: the `start_background_task` tool, `tasks/background_agent.py` and its Redis job store are gone (CS-20). A long job Molly is asked for runs inline under the chat time budget. `make_redis` (the Redis client for job state) lives in `services/document_export.py`, which is its only user.

Routing lives in `app.conf.task_routes` (`celery_app.py`). Browser work goes to
`permits` / `clearinghouse`; everything else defaults to `celery`. Two rules hold
there, and both fail silently when broken:

- **A task routed to a queue no worker consumes is accepted and then sits in the
  broker.** Nothing raises, nothing retries, and no metric moves — it simply
  never runs until something subscribes. `APP_AGENT_QUEUE_NAME` (default
  `celery`) is what moves the agent families — `AGENT_TASK_GLOBS`:
  `agent_runner`, `event_agent_runner`, `autopilot`, `agent_actions`,
  `agent_digests` — onto a dedicated queue, and
  it stays on the default until a worker consuming `agents` is actually running
  in that environment. Setting it is a deploy-time change, not a code change,
  and the value is stripped and rejected when blank for the same reason: a
  trailing space in the env var mints a queue nobody serves. Locally the same
  rule applies — set it only if your compose worker actually runs with
  `-Q agents`, otherwise leave it alone and agent tasks stay on `celery`.
- **DB-only, timer-driven work must not queue behind long agent runs.**
  `automation_runner` is deliberately not in `AGENT_TASK_GLOBS`: it carries
  `reap_zombie_runs`, the beat job that resets runs whose worker was SIGKILLed,
  agent runs included — a reaper behind the wedge it clears is useless. Work
  that sits *inside* a glob but must not follow it is listed by exact name in
  `AGENT_QUEUE_EXCEPTIONS` (exact names beat globs in Celery's router), the same
  device the permit sweepers, the permit-health orchestrator, the two
  agent-action sweeps and the digest pass use.
  `tests/workers/test_agent_queue_routing.py` and `test_permit_sweeper_routing.py`
  hold both rules.

`tasks/domain_event_relay.py` drains the domain-event outbox `fm-core` writes
to (see that repo's `CLAUDE.md`). **None of this is true at the pin in
`pyproject.toml` until it moves past the `fleetmule-core` release carrying
`domain_events`** — the table, the model and `emit_domain_event` all live
there. `_outbox_available` is what makes that window survivable: nothing
enforces the merge order (a branch landing before the pin bump can still be
green where its tests skip on the older core), and without the check
beat would collect a `ModuleNotFoundError` four times a minute for as long as
it lasted. With it the relay logs one line per process and does nothing; no row
is written in that window either, so nothing is lost. Beat every 15s under a
Redis `SET NX` lock,
claiming with `FOR UPDATE SKIP LOCKED` so two passes take disjoint rows. Three
things about it read like bugs and are not:

- **Its lock TTL is longer than its beat interval**, the opposite of
  `poll_due_tasks`. The lock is released in a `finally`, so the TTL only bounds
  recovery from a killed worker; set under a pass's own duration it would
  expire mid-pass and let every tick start another.
- **It enqueues, then commits `published_at`** — never the reverse, and in one
  transaction with whatever bookkeeping the subscribers wrote. A crash between
  the two re-delivers, which is recoverable; committing first would lose the
  dispatch with the row marked done. **Every subscriber must be idempotent.**
- **A failed dispatch waits `RETRY_BACKOFF` before it is reconsidered.** The
  usual cause is an unreachable broker, which fails the whole batch
  identically, so retrying on each 15s tick would spend all five attempts
  inside a minute and dead-letter the entire outbox over a blip. A
  `SoftTimeLimitExceeded` is charged to no event at all: the batch stops there,
  what was already dispatched is still committed, and the rest stay pending.
  Terminal rows carry `failed_at`; `attempts = 0` there means the relay
  declined to dispatch (soft-deleted carrier) rather than gave up.

`dispatch_domain_event(db, event, redis=…)` is the seam subscribers plug into.
It takes
the session holding the claim on purpose: a subscriber's own run row has to
commit with `published_at`, or a crash between two commits leaves a run
recorded for an event still pending. Like `automation_runner`, the relay stays
off `AGENT_TASK_GLOBS` deliberately: it is what *starts* event-driven agent
runs, so behind them it would be delivering the events that wake the next runs
from behind the last ones.

It feeds `services/event_trigger_dispatch.py`, which turns one event into runs
for the carrier's `event_agent` subscriptions. Five gates, cheapest first:
match (type, entity, source, payload conditions) → the carrier's
`assistant.event_agents_enabled` → for a trigger that wakes the orchestrator,
whether Molly is paused (see below) → a daily cap → a Redis cooldown keyed on
the *entity*, not the event. Only the last step is a guarantee: the run row's
`uq_run_per_task_event` is what makes a redelivery a no-op, and everything
above it only makes refusing cheaper. Redis being absent or broken dispatches
rather than refuses — the index still holds, so an outage costs coalescing and
not correctness.

**The message goes out before the run row commits**, keeping the relay's own
ordering. That leaves a window where a worker cannot see the run yet, which
`event_handler_runner` and `event_agent_runner` handle by retrying rather than
giving up; if the transaction rolled back instead, the row never appears, the
retries run out, and the event is still pending for the next pass. Committing
first would close that window and open a worse one — a run nobody executes and
an event marked done.

Two runners, on purpose. `event_handler_runner` executes a named function from
`event_handlers.EVENT_HANDLERS`: no model call, no credit check, default queue.
`event_agent_runner` wakes the orchestrator, charges `CATEGORY_MOLLY_AGENT`,
and is routed to the agent queue by `AGENT_TASK_GLOBS`. Charging the
deterministic path would spend a carrier's AI allowance on arithmetic and stop
it noticing things the moment the allowance ran out.

`workers/headless_run.py` is what `event_agent_runner` and `agent_runner`
share — the two callers that run a model unattended, not the deterministic
one, which needs no identity at all. It carries identity, membership, credit and
the pause check, and builds the deps (`build_headless_deps`, which marks the run
`unattended`). It does **not** run the model: **an unattended run is one
`Molly.run_unattended(UnattendedRequest(...))` call** (CS-20; `workers/unattended_run.py`
holds the worker's `Molly` per usage source, `UnattendedUsageSink` and
`failure_message`). That is the chat turn runner, so a run has chat's usage limits
(`chat_usage_limits`, 50 requests, no token cap), the model chain's retries (no
whole-run retry anywhere), the turn's wrap-up and tool-result clearing, and a time
budget (`RUN_BUDGET_SECONDS`, 1400 s, under the 1500 s Celery soft limit). The
runner's prefix goes in as the run's `instructions`.

A run ends by *choosing* `Done`, `NeedsHuman` or `Proposed` (`fleetmule_agents.unattended`)
rather than prose the platform greps: nobody is reading, so a report that asks a
question is no report, and `NeedsHuman` is how Molly says so. `Done.output` carries
the outcome and `Done.reply` its text. `NeedsHuman` is delivered like a report
*and* opened as an owned task through `workers/headless_outcome.open_question_task`
(`agent_task_service.create_or_touch`, keyed per automation and entity, assigned
by suggested role with the carrier owners as fallback). An inconsistent outcome (empty, ending
in a question, an unresolved sub-agent marker) is retried inside the same run by
the outcome functions; there is no validator model and no corrective turn. A run
that raises `UsageLimitExceeded` is **not** a failed run: the turn runs one wrap-up
turn with tools off and the run delivers a `Done` whose report leads with "Stopped
at budget", flagged `stopped_at_budget` on the run's `output_data`. A `Failed` turn
becomes `UnattendedRunFailed`, which each runner's existing failure path records
on the run row. The usage row is the turn's own (`UnattendedUsageSink`: core's
`WebChatUsageSink` under `cron_agent` / `event_agent`, booked to the automation's
author whoever the run acted as via `BILLED_USER_KEY`), so a run that fails its
preflight books no row.
Identity is deliberately *not* shared: a scheduled
automation runs as its author or not at all, while a platform-seeded trigger
has no author and stands in as an active `carrier_owner` via
`resolve_system_run_identity`. Giving the scheduled path that fallback would
hand a run whose author is gone access nobody granted.

`EVENT_HANDLERS` is also the contract with `fm-core`: the catalog there is
seeded against `frozenset(EVENT_HANDLERS)`, so a subscription is never written
for a handler this deploy cannot run.

The permit inventory sweep is a per-carrier system `ScheduledTask` (`permit_inventory_fetch`), not a beat job: it is provisioned only for a carrier that has a state portal configured, and is pausable, so it belongs in that carrier's Automations list rather than in `beat_schedule`. Its handler (`automation_runner._handle_permit_inventory_fetch`) only *queues* work — the fetches themselves carry a one-hour limit on the single-slot browser queue, so a handler that waited for them would hold an automation slot all night for no gain.

Three things keep the nightly sweep from burying that queue, and the first two live in `fleetmule_core.services.permit_automation_service`:

- **The window.** `schedule_type=daily` at a fixed local time in `America/New_York` (23:00–07:00), an IANA zone rather than a fixed offset so the window does not drift an hour into the morning for the eight months the US is on daylight time. `in_sweep_window()` is re-checked *in the handler*, not only at schedule time: the automation queue can back up, or a restarted worker can drain a backlog hours late, and queueing browser work into the working day is exactly what the window exists to prevent.
- **The spread.** `sweep_slot(client_id)` gives each carrier a distinct minute inside the window, derived from the carrier id (stride coprime with the window length, so consecutive ids — carriers are commonly created in batches — do not land in a block). Without it every carrier becomes due at 23:00 sharp and a hundred hour-limited jobs race one worker.
- **The guards the permits screen already applies**, shared through `permit_fetch_service.prepare_inventory_fetch`: one live run per portal, and a ten-minute cooldown after the last.

A carrier's own portals are queued with no delay and simply run in order. **Never reintroduce a Celery `countdown`/`eta` here.** It buys nothing (the queue serialises them anyway) and `fetch_full_inventory` runs with `acks_late=False`, so a delayed message is acked the moment the worker receives it and then held in that worker's memory — every not-yet-due fetch is silently lost on a deploy, leaving job rows `pending` until the stale sweeper writes them off.

Each row the sweep creates carries `audit_on_complete`, which is the only thing separating it from a manual fetch: on completion the worker compares the snapshot against the fleet's in-service tractors and either alerts on the gap or — when the carrier has switched on `carrier.settings["permit_auto_enroll"]`, off by default — enrols the missing units. The flag lives on the row rather than in the task arguments because New York's fetch is two-phase (`request_hut_vehicle_list` fires the request; an OSCAR CSV arriving hours later completes it through a different task), and an argument survives neither that hand-off nor a worker restart. Auto-enrollment spends the carrier's money on the portals that charge per vehicle, so every path that cannot read the settings block resolves to off.

Off is not "do nothing": the alert's Telegram copy carries an inline button, and tapping it opens a confirmation naming the portal, the count and the per-truck cost before anything is dispatched. **That button is handled by `fleetmule-agent-tgbot`, a separately deployed and separately pinned service** — this app only mints the `callback_data`, and a prefix whose handler is not deployed yet renders a button that silently does nothing. Both ends read the prefixes, the fleet-vs-portal comparison, and the enrollment dispatch from `fleetmule_core.services.permit_enrollment_service`, which is why that logic lives in core rather than in `services/permit_inventory_audit.py` (which keeps only the orchestration the sweep owns).

**All three enrollment surfaces share one Redis claim** (`claim_enrollment`, keyed by carrier + portal + vehicle): the permits screen's `add_vehicle_to_portal` endpoint, the Telegram button, and the sweep's auto-enrollment. The endpoint returns 409 on a held claim, and the web client renders 409/429 as a *warning* rather than an error — a red toast on "already running" reads as a failure and invites exactly the retry the conflict exists to prevent. A claim is released only when the dispatch provably did not happen (`send_task` raised, or the synchronous HTTP-portal call failed); once a message is on the queue the worker is the only party that knows the outcome, and an enrollment whose outcome is unknown must wait out the TTL rather than be re-sent.

The daily prompt-evolution pass (`src/services/prompt_evolution/`, beat task `prompt_evolution_pass`) analyses Molly turn telemetry, files bug-candidate issues, and drafts prompt-improvement PRs on the agents repo. It no-ops unless the `APP_PROMPT_EVOLUTION__*` GitHub App credentials are set — credential presence is the on/off switch, there is no separate flag. Reviewer/operator guide: `docs/prompt-evolution.md` in fleetmule-agents.

## Architecture

### Multi-Tenant Design

All resources are scoped to a `client_id` (carrier/company). `ClientDep` dependency enforces tenant isolation — **all users, including `super_admin` and `admin`, must have explicit `user_carrier_roles` membership to access carrier-scoped resources; there is no automatic admin bypass**. Carrier-role users must also pass a carrier-tier permission check via `require_carrier_permission`. Nested routes follow `/api/v1/carriers/{client_id}/...` pattern (RBV2.7 removed the legacy `/clients` BC shim).

UnifiedChat scoping (`get_uc_carrier_scope()`) returns a `UcScope(carrier_ids, include_null)` tuple. `carrier_ids` is the explicit `user_carrier_roles` membership list (same as every other carrier dep — no admin bypass). `include_null` is `True` only for `super_admin`/`admin`, granting them visibility of `carrier_id IS NULL` rows in `uc_contacts`, `uc_conversations`, `uc_inboxes`, `uc_messages`, and `uc_attachments` (the platform primary inbox). Non-admins never see NULL-carrier rows.

Within that scope, per-role channel toggles (`services/unifiedchat_service/channel_permissions.py`) decide which messages a user may read and act on; send and view are one toggle. Three things every new UnifiedChat path has to keep:

- **Reads go through the shared helpers**: conversation lists and counts filter with `visible_conversations_clause`, message reads with `viewable_messages_clause`, single records with `conversation_visible_to` / `message_viewable_by` (the attachment and call routes' only access check); a send on a conversation checks `assert_can_send_on_conversation`. Filtering after a `LIMIT` returns short pages. All of them judge a conversation at its own carrier (`UcConversation.carrier_id`, not the message's or the inbox's): by its inbox's toggles when that carrier owns the inbox, otherwise by the toggles of every inbox the carrier owns combined — the case is a carrier conversation on the primary inbox, where contact merge leaves a claimed guest's thread. `get_allowed_channels` / `assert_can_send_channel` are for actions on an inbox itself.
- **Every `MESSAGE_CREATED` / `MESSAGE_UPDATED` / `CONVERSATION_CREATED` / `CALL_STATUS_UPDATED` payload carries `inbox_id` and the message's `channel_type`** (a call status event may omit the latter). The socket (`ws_channel_visibility.py`) drops an event without its inbox for anyone short of `inboxes.manage`, and judges a shared-number call (platform inbox plus `audience_carrier_ids`) on the audience carriers' inboxes. Calls need the phone channel on both providers: the Twilio and RingCentral token mints leave out an inbox without it (the RingCentral refresh 404s), the Twilio fan-out rings only operators holding it, the switch routes 404 a call without it and `answered` ignores it. A RingCentral call rings every softphone registered on the inbox's extension, so the token is the only gate there.
- **Every writer of `UcInbox.email` / `phone_number` / `telegram_id` checks that no other inbox holds the value**: the inbox create/update routes call `inbox_identifiers.assert_identifiers_available` (409), the email OAuth callback refuses a newly granted mailbox with `identifier_held_elsewhere`, and the primary inbox's startup bootstrap only logs a conflict. Inbound routing resolves by those identifiers through `first_inbox_where`.

Resource-specific dependencies (`DriverDep`, `CandidateDep`, `VehicleDep`, `DocumentDep`, `TaskDep`, etc.) validate that the resource belongs to the client and handle 404s. `DriverDep` and `CandidateDep` load the same `drivers` row but each names only its own path id — `{driver_id}` or `{candidate_id}` — because a dependency declaring both publishes the other as a query parameter on every route, and the agent tool manifest then offers the model two ids for one record.

`VehicleDep` refuses an archived vehicle with a 400, which suits a write. Reads take `CarrierVehicleDep`, the same tenant check without that refusal: the vehicle page and its history lists, which the Archived tab and a driver's assignment history link to, and unassign, which is how a driver comes off an archived unit. On `VehicleDep` the page answered "Vehicle not found" for every archived unit (ENG-891).

A dependency for a resource nested under another in its path resolves the parent and checks the child against it (`TaskAttachmentDep` takes `TaskDep`; `PMScheduleDep` resolves its vehicle without `VehicleDep`'s archived refusal, so a schedule on an archived vehicle can still be updated or deleted): checked against the carrier alone, `/vehicles/999/pm-schedules/3` acted on schedule 3 whichever vehicle it belonged to.

### Request Flow

1. Middleware (execution order, outermost → innermost): `RBACCacheMiddleware` → `ProxyHeadersMiddleware` → `RequestIDMiddleware` → `AccessLogMiddleware` → `CORSMiddleware` → `SessionMiddleware`. `RBACCacheMiddleware` provides a per-request RBAC permission cache (see `docs/rbac-v2/policy.md`).
2. Dependency injection: `AsyncSessionDep` (DB session), `CurrentUser` (JWT → active user), `ClientDep` (tenant validation)
3. Permission check: `require_carrier_permission("key")` or `require_system_permission("system.key")` on route `dependencies=[]`
4. No admin bypass: **all users including `super_admin`/`admin` must have explicit `user_carrier_roles` membership** for the carrier. There is no automatic bypass — admins get access by being assigned `carrier_owner` via `auto_assign_carrier_owner()` or equivalent.

### Web chat (CS-22)

`routes/chat.py` is auth, the 404/409/429/503 checks, the run claim and the rows
a turn leaves; the turn and its stream are `fleetmule_agents.Molly` (one per
process, `services/chat/molly.py`, built from `WebSurface` + core's
`DbHistoryStore` / `WebChatUsageSink`). Per request: `_build_deps` -> claim the
conversation (409) -> `Molly.open_web_stream(ChatRequest, on_done=, on_failed=,
before_turn=)` (credit check first: `TurnFailedError` with tag `credit_limit` ->
HTTP 429, before any row or response exists) ->
`StreamingResponse(stream, headers=stream.headers)`. The user row is written in
`before_turn` (`TurnRecorder.store_user_message`, own session), first; a failure
there fails the turn (error chunk, `on_failed`, model never called) and
`on_failed` writes no tombstone because `user_row_stored` is false. The attachment
offers are stored next, best-effort (`persist_chat_file_offers` catches its own errors). The stream (task, queue,
ack, keepalive, screening, Vercel AI encoding, Stop) is agents'
(`fleetmule_agents/web_stream.py`); do not rebuild any of it here. Do not add
timeouts, retries, fallbacks, media reading or usage rows here: they are the
facade's. The one thing the route passes is the turn's clock:
`ChatRequest.budget_seconds = APP_CHAT_TURN_BUDGET_SECONDS` (default 300 s), so
`turn_deadline` applies and a stalled leg ends the turn with a tag. `TurnRecorder`
is the two hooks: `on_done` stores the assistant row from `TurnResult` (reply as
shown, the file / approval cards beside it in `attachments`, the run id) and the
turn's carrier; `on_failed` stores the tombstone (`TurnFailure.text`, plus
carrier switches and guides) and the carrier a `Failed` carries. Both open
sessions of their own. The history endpoint returns the stored cards as
`attachments` (files) and `action_cards`; carrier switches (stored as
`{"kind": "carrier_switch", id, name}`, in order; also on a failed turn's
tombstone) come back as `carrier_switches: [{id, name}]` and guide cards
(stored as `{"kind": "guide", ...payload}`) as `guides`, so the "Now working in
X" divider and the guide steps survive a reload (the `data-guide`
wire chunk stays transient). Suggested actions are not a web chat
feature (agents keeps them off); a stored `kind: suggested_actions` entry is
skipped on read. Wire chunks (`data-narration`, `-file-card`, `-action-card`,
`-guide`, `-text-retracted`) are all `transient`;
`data-credential-prompt` comes from agents' `CredentialPromptEvent` because
`WebSurface` declares `CAP_CREDENTIAL_PROMPT` (transient via
`is_transient_event`, never persisted). The facade opens the one `molly_turn`
span; the route opens none. The conversation key is
`history_key(conversation_id, user_row_id)` (the snapshot is saved on that row)
and the 409 claim is a Redis `SET NX EX` with a process-local fallback. File and
history caps (10 files, 25 MiB, 60 history messages) come from
`src/settings/chat.py` and `configure_agents`. Uploaded files go to the facade as `FileInput(data, ref)`;
the reference resolves later through `WebSurface.resolve_attachment`.

**The turn has its own database session (SR-17).** `deps.db` is not the request's session (`get_db` never commits and a `StreamingResponse` can outlive it): `_stream_turn` opens a `TurnDb` (`services/chat/turn_session.py`, same factory as `TurnRecorder`) and the in-process Tier-1 writes (carrier memories, `upload_file_to_platform`, escalation audit rows) go through it. `on_done` **and** `on_failed` (a `Failed`, a crash, Stop) commit it before the recorder writes its rows, so a write a tool reported to the person is never silently rolled back (the Telegram handler does the same: it commits after a handled failure and rolls back only when an exception escapes). It rolls back, and logs, only when the session is in a failed state or the commit raises. It is closed by the settle, by the stream's done callback (backstop for a turn that ends without a hook) and when no stream was produced. `deps.user` is reloaded in that session. The request's `db` is used only before the stream (carrier resolution).

A browser disconnect (reload, closed tab) does **not** cancel the turn: the
`WebStream` owns the turn's task, keeps draining while discarding frames, and the
hooks store the assistant row (or the tombstone) as if the client were connected.
The run claim is released by `stream.add_done_callback`, so a send meanwhile still gets 409.
The facade's turn budget is the upper bound; the web client polls for the reply.
An explicit Stop is `POST /api/v1/chat/conversations/{id}/stop` (and the alias
`/api/v1/carriers/{client_id}/chat/conversations/{id}/stop`): 204, idempotent, it
calls `stream.cancel()` on the conversation's stream (`_live_streams`), the facade books
the turn as cancelled and `on_failed` stores a `Stopped.` tombstone.
Process-local: a stop that lands on another API process finds nothing to cancel.
A stopped turn's carrier is not saved (no `TurnDoneEvent`): a `use_carrier` made in
the stopped turn is lost and the next turn starts on the carrier from before.

**The carrier is conversation state (CC-06).** The canonical routes are the
user-scoped `/api/v1/chat/conversations*`; `/api/v1/carriers/{client_id}/chat/...`
are aliases for one release. `chat_conversations.client_id` is the carrier Molly is
working in (mutable, NULL until one is known) and `carrier_confirmed_at` is when
the user last named it. Rules that bite:

- **A conversation is found by id and owner only.** `_get_conversation_or_404` has
  no carrier argument; the alias routes' `ClientDep` checks the user belongs to the
  path carrier, and nothing compares it with the conversation's. Do not bring the
  `conv.client_id == path` check back: `use_carrier` moves the row's carrier, so
  the old URL would 404 a live conversation.
- **`_build_deps` always fills `available_carriers`** (`_user_carriers`: the user's
  live `user_carrier_roles` memberships, soft-deleted carriers left out, no admin
  bypass), restores `client_id`, `active_carrier_name` and `carrier_selected_at`
  from the row, and sets `carrier_confirmation_max_age_seconds` to 24h
  (`CARRIER_CONFIRMATION_MAX_AGE_SECONDS`). The start carrier
  (`_resolve_turn_carrier`) is, in order: the row's carrier while the user still
  belongs to it; their only carrier (confirmed, every turn); the carrier of their
  most recently active other conversation (unconfirmed: reads go ahead, the first
  write asks once); none. A page carrier is the optional `carrier_id` on
  `POST /api/v1/chat/conversations` (403 for a non-member) and stamps
  `carrier_confirmed_at` at creation; the carrier alias create does the same with
  its path carrier. Agents drops that stamp on the first turn when the user never
  named the company and has 2+ carriers, so the first write there asks once.
- **A conversation is created already carrying its start carrier** (`_start_carrier`:
  hint, else the only carrier, else the last-used one stored unconfirmed, else NULL),
  so the create response shows `carrier_id` / `carrier_confirmed` before the first
  reply. `_create_conversation` reuses the user's newest non-archived conversation
  with no messages (and no running turn) instead of inserting another, refreshing
  its title, carrier and `updated_at`; the response is the same 201 either way.
- **The turn's carrier is written back by `TurnRecorder`** (`persist_carrier` ->
  `ChatService.set_conversation_carrier`) from `TurnDoneEvent.carrier_id` /
  `carrier_confirmed_at`, and from `TurnFailedError.failed` when the failure carries
  a carrier (never clears it). The row after a turn equals `Done.carrier_id`.
- **Credit is checked per carrier.** `open_native` checks the start carrier
  (`ChatRequest.credit_checked` is then set, so the turn does not ask again);
  `_credit_ok` stays as `credit_check` so `use_carrier` asks it about the target. A
  turn with no carrier is not checked. Its usage row is booked by core's
  `WebChatUsageSink` with `carrier_id` NULL and the user id; the api readers of
  `usage_records` (`prompt_evolution/signals.py` filters `carrier_id IN (...)`,
  and `usage_categories.py` never read the column) tolerate it.
- **Reads:** list/get return `carrier_id`, `carrier_name`, `carrier_confirmed` (the
  user named it within 24h, or it is their only carrier) and `carrier_confirmed_at`.
  A carrier the user no longer belongs to reads as NULL, and the canonical list
  leaves such conversations out. The list takes an optional `carrier_id` filter;
  the carrier alias list filters to its path carrier.
- **`data-carrier`** (`CarrierChangedEvent`, `{id, name, confirmed_at}`) passes
  through the web stream as an ordinary data chunk and, unlike the cards, is
  **not** transient: it is the conversation's state. `TurnRecorder` also stores each
  switch on the assistant row, so history returns `carrier_switches` (and `guides`)
  and a reload redraws the dividers.

### App Lifespan (src/main.py)

Startup sequence:
1. `_configure_agents()` — configures `fleetmule_agents` from `APP_AGENTS_CONFIG` JSON + fallback API-key env vars; no-op when `CHAT_ENABLED=false`. Sets `_agents_configured` flag that chat endpoints read (returns 503 when false).
2. `probe_providers()` — seeds provider health tracker so `build_model()` ranks unhealthy providers last in fallback chains (only when agents configured).
3. `init_db()` — connectivity verification only (no schema creation).
4. `seed_rbac_v2(db)` — idempotent permission + role seeding from `fleetmule_core.rbac.seed`.
5. `sync_system_templates(db, templates_dir=src/templates/system)` — syncs system document templates.
6. `ensure_initial_admin(db, INITIAL_ADMIN_EMAIL)` — idempotent initial admin bootstrap (all environments).
7. `seed_dev_data(db)` — only when `DEBUG_SEED_DEV_DUMMY_DATA=true`; tolerates `IntegrityError` from parallel workers.
8. SMS service init (forces webhook auto-registration).
9. UnifiedChat: `UcEventDispatcher` built from Redis + `AsyncSessionPool` + Celery, attached to `app.state.unifiedchat_dispatcher`; listeners registered via `register_listeners()`.

The lifespan is composed inside `_mcp_http_app.lifespan(app)` so FastMCP's `StreamableHTTPSessionManager` starts first.

### Telemetry (src/telemetry.py, PAI-B6)

Logfire is bootstrapped per *process*, independent of chat config:
`init_telemetry(service)` runs in the FastAPI lifespan (`fm-api`), Celery
`worker_process_init` (`fm-worker`, or `fm-browser-worker` when the worker
consumes only `clearinghouse`/`permits`) and `beat_init` (`fm-beat`). It calls
fleetmule-agents' public `configure_observability(AgentsConfig)` rather than
`logfire.configure` itself, so `include_content`, `include_binary_content=False`
and the log-bridge denylist stay one code path; then `logfire.instrument_celery()`
once. No-op unless `APP_LOGFIRE_ENABLED`; no export without `APP_LOGFIRE_TOKEN`.
Rules that bite:

- **Never configure in the Celery parent** (`worker_init`): the exporter thread
  must live in the forking child. Flush is `worker_process_shutdown` (child
  recycle at `worker_max_tasks_per_child`), `worker_shutdown` (solo pool) and
  `task_failure` (soft limit); the hard `task_time_limit` SIGKILL cannot be flushed.
- **Don't re-call `logfire.configure` to add options** (e.g. sampling): it
  resets service name/token. Add a hook to agents' `configure_observability`.
- `agents_setup.configure_agents` takes its `logfire_*` defaults from
  `telemetry.logfire_defaults`, so its later `configure()` has the same
  fingerprint and does not swap a worker's service name back to `fm-api`.
- **Needs the `logfire[celery]` extra** (`opentelemetry-instrumentation-celery`).
  Absent, `init_telemetry` logs `telemetry_init_failed` and carries on (spans
  still export, just no task spans) - add the extra to `pyproject.toml` + lock in
  the release flow.
- **Sampling: none (100%).** The 15s relay pass is ~345k spans/month idle
  (beat `apply_async` + worker `run`), and the acceptance check counts passes.
  Escape hatch is described in `src/telemetry.py`.

### Settings (src/settings/)

`Settings` inherits from `InfraSettings`, `ThirdPartySettings`, `ChatSettings`, `SecuritySettings`, `BaseSettings`. Loaded from `.env` with prefix `APP_` and nested delimiter `__`. Singleton via `@lru_cache` on `get_settings()`; `prod` env forces `DEBUG=False`, `LOG_LEVEL=INFO`, `ENABLE_DOCS=False`.

### Autopilot rollout switches

Reading a carrier and acting on one are separate questions, and each has its
own switches. Molly reads a carrier's inbound messages only when **three**
agree, and they are three because they answer to three different people:
`APP_AUTOPILOT_ENABLED` (the platform), `APP_AUTOPILOT_CARRIER_ALLOWLIST` (ops),
and `CarrierAutopilotConfig.enabled` (the carrier's own settings page). A fourth
decides whether she may then act. `services/autopilot/pilot.py` owns both
questions and the reasoning.

Two things are easy to get backwards:

- **Empty means *no* carrier**, not "unrestricted". Reading is billed — a model
  round-trip and a metered `uc_autopilot_triage` row per inbound message — and
  the carrier's own toggle is on a page the carrier controls, so without the
  allowlist "who are we paying to read" is answered by whoever clicked it. An
  environment that never sets the variable spends nothing.
- **The gate goes above `classify_message`, never below it.** That call *is* the
  cost, so a check further down stops the action and still pays for the read.
  The listener's pre-flight asks the same question through the same function,
  which saves the queued task and the log line; `triage_service` is the
  authority.

Triage is not the only autopilot path that runs per carrier. `claim_sla`'s
deadline sweep is a proactive outbound send on a timer, otherwise gated only by
the carrier's own two switches, so it carries the same allowlist filter — in
its SQL, beside those switches, because the sweep is budget-capped and a
post-query skip would spend the budget on carriers that can never escalate.
Without it, flipping `APP_AUTOPILOT_ENABLED` on for the pilot would start
alerting every carrier who happens to have turned claim autopilot on. It
deliberately ignores the *live* list: the deadline is the carrier's own
whoever opened the claim, and suppressing the alert would let it pass in
silence. Any third path that runs per carrier needs the same question asked of
it.

`APP_AUTOPILOT_LIVE_CARRIERS` decides what happens *after* a read, and **shadow
is the default**: an allowlisted carrier not named there classifies, records
what Molly would have done as a `suggested` action event, and stops. That
status is what keeps a shadow run out of the ladder — `record_action` returns
before touching any counter for a status outside `executed`/`prepared`.

What shadow changes for the carrier's people is small, and worth knowing before
one goes on. A would-act disposition collapses to `suggest` rather than
`manual`, and `suggest` is what the `conversation_updated` event carries — but
nothing in fm-web reads that field today, so no screen offers the action. The
visible trace is the activity log's "Not run" rows and, on the claims path,
pattern rows appearing in the Rule Manager. A surface that later renders
`suggest` as a one-click offer will make it on shadow carriers too, and what
the operator does with it is a human action, which shadow does not gate.

Both lists are empty-means-nobody, and in the same direction on purpose: being
named once buys a read, acting has to be asked for separately. A carrier added
to the pilot and forgotten in the live list stays in shadow, so an edit made at
speed costs a measurement rather than an action on somebody's account. Naming a
carrier live without allowlisting it does nothing — the live list widens what
follows a read, it never authorises one.

Setting a carrier up for shadow means both of the carrier's own switches, not
just `enabled`. The claims spine bootstraps — it offers to act on the first
occurrence, with no ladder history — only when `claim_autopilot_enabled` is on,
so a carrier without it has nothing to measure on the claims path until the
humans have promoted a rule there themselves.

Both accept `62,17` as well as `[62, 17]`, because an ECS task definition
carries the former. That needs `NoDecode` on the annotation: the env source
decodes JSON for a complex type *before* any validator runs, so without it the
comma form raises `SettingsError` out of the source — and the deploy that fails
to boot is the one turning the pilot on.

### Route Hierarchy (src/api/v1/api.py)

Top-level: `/auth`, `/users`, `/admin`, `/notifications`, `/public`, `/webhooks`, `/research`, `/document-templates`, `/vehicles/vin-decode` (and its doubled twin — see below), `/esign` (global), `/twilio`
Carrier-nested: `/carriers/{client_id}/{drivers,candidates,documents,esign,vehicles,tasks,compliance,credentials,insurance-contacts,scheduled-tasks,search,users,bot-groups,bot-dms}`
Deep-nested: `/carriers/{client_id}/vehicles/{vehicle_id}/pm-schedules`, `/carriers/{client_id}/candidates/{driver_id}/pev`
UnifiedChat: `/unifiedchat/{conversations,contacts,inboxes,messages,attachments,ws}` + `/unifiedchat/webhooks/{telegram,agentmail,sms,calls}`
Chat (mounted directly on `app`, not under `api_router`): `/api/v1/chat/conversations` (canonical), `/api/v1/carriers/{client_id}/chat/conversations` (alias for one release), `/api/v1/chat`, `/api/v1/users/me/...` (preferences)

The chat conversation lists are the history a person goes back through, since
every chat entry without `?c=` starts a new conversation in fm-web. So they
leave out conversations with no messages, sort by the newest message
(`last_message_at` — `updated_at` only moves when the model changes), and title
an untitled conversation from its first user message; all three are derived on
read. `…/messages?tail=true` returns the newest page, still oldest first.

A list route that sorts should take `sort_params_for(<its allowed_columns>)`
rather than the bare `SortParams`, so the `sort_by` description a caller
reads — and the tool schema a model reads — names exactly the columns it
accepts; any other value still falls back silently to the default. The driver,
candidate and vehicle lists do; the rest still carry the bare `SortParams` and a
description that names nothing. The vehicle list is what that costs when it is
missing: production has the fleet agent asking it to sort by `updated_at`, a
column the bare description named neither way, getting `created_at` without
being told, and reporting creation order as recency (ENG-809).

A nullable column in such a mapping also belongs in the route's `nulls_last`
set. PostgreSQL leads a descending sort with the rows that have no value and
SQLite leads an ascending one, so the suite orders the opposite way from
production and no behavioural test can show it — `test_vehicles.py`'s
`test_every_nullable_sort_column_orders_its_nulls_last` compares the two sets
in both directions instead.

A user's Telegram link is read through `utils/telegram_link.py`, never off
`users.telegram_chat_id`. Telegram answers a deleted account, a blocked bot or
a missing chat with a permanent error; fleetmule-core records that on
`users.telegram_disconnected_at` and the chat id stays, so the column is truthy
long after nothing can be delivered. `telegram_delivery_target` is what every
send asks, `dead_link_reason` is what a failed send is classified by, and
`telegram_link_fields` is what the member and admin reads report — `has_telegram`
there means *reachable*, with `telegram_disconnected` telling "never set up"
from "set up and broken". `notifications.send_telegram` spends its three
Celery retries on a 5xx only: a dead chat is unlinked and any other 4xx is
recorded and dropped.

`PATCH /users/me` writes neither `telegram_chat_id` nor `email`: a request
naming a different value is refused with 400, and one repeating the stored
value (an email in any spelling) is a no-op, since a form that reloads the
profile and sends it back re-sends both; `telegram_chat_id: null`
disconnects, as `DELETE /users/me/telegram` does. A chat id is set only by
fleetmule-core's `consume_telegram_link_token`, run by
`fleetmule-agent-tgbot` — the token is what proves the Telegram account opened
the link, and the same call moves the id off any other holder and clears the
dead-link marker (ENG-1016). Once a link commits, core queues
`tasks/account_notices.send_telegram_linked_notice` by name, which emails the
owner who linked and how to disconnect; it sends nothing for a link that has
changed since (ENG-1031). No route changes an address — the admin update
takes none — so it is a support change, since nothing on this route proves
the new one is the caller's (ENG-1017).

The vehicle list's `search` reaches a unit's notes and its `has_notes` filter
selects the units carrying one, both from fleetmule-core. At a pin that
predates them, `VEHICLE_NOTES_IN_CORE` (`endpoints/vehicles.py`) leaves
`search` describing itself as it did and swaps `VehicleNotesParams` for a
dependency with no fields, so the route offers no `has_notes` at all. Absence
rather than a refusal, because that parameter is what `fleetmule-agents` keys
Molly's notes routing on (`platform/fleet.py::unit_notes_in_manifest`): a
schema offering a filter the service cannot run would turn the routing on and
make every call fail. The guard, `VehicleNotesParams` and
`requires_eng809_core` all go with the pin bump — the comment on the guard
lists them.

A truck's ELD tablets and toll transponders are `/carriers/{client_id}/equipment`
(`endpoints/vehicle_equipment.py`, ENG-807), tagged `agent:fleet`, gated on
`fleet.view` / `fleet.manage`. Each vehicle-list row and `get_vehicle` carry
`equipment_types`; every other route answering with `VehicleRead` leaves it
`null`, because `[]` there would say "no devices" about a truck nobody looked
up. Every id a handler takes — the body's `vehicle_id`, a move's target, the
path's `equipment_id` — is checked against the carrier, and the create and move
targets against the unit being archived.

Tags (ENG-818) are a carrier's own AWS-style key/value labels on drivers,
candidates and units, stored by fleetmule-core's `resource_tag_service`.
`endpoints/resource_tags.py` adds (`POST …/{id}/tags`, value replaced for a key
already carried) and removes (`DELETE …/{id}/tags?key=…`) under each record's
own prefix and behind its own edit permission — `drivers.edit`,
`hiring.manage`, `fleet.manage` — so a person reached as a driver and as a
candidate has one set of tags and two doors to it. `…/tags/{drivers,vehicles}`
lists the keys and values in use. None of those routes carries an `agent:*`
tag. `list_drivers`, `list_candidates` and `list_vehicles` take a repeatable
`tag` (`key`, `key=value`, or `key=` for no value; all must match) and every
row and single read carries `tags`, null where a route did not look them up.
Molly Query's catalog excludes `resource_tags` until it is reviewed.

The driver and candidate lists take inclusive `<date>_from` / `<date>_to`
ranges on `date_of_birth`, `date_of_hire`, `license_issue_date` and
`license_expiry` (`src/api/v1/person_date_params.py`, fm-core's
`PersonDateFilters`). At a fleetmule-core pin that predates them,
`PERSON_DATE_FILTERS_IN_CORE` leaves the lists with no date parameters and no
issue-date sort — exactly as before — so the app still boots; the tests carry
`requires_eng677_core`. Delete both with the pin bump past that release.

`GET /carriers/{client_id}/active-counts?dates=…` answers "how many drivers,
tractors and trailers were active on these dates" — up to 31, none after today
UTC. Nothing stores a daily count, so `services/active_counts.py` rebuilds each
from the rows' dates, and a past date is an estimate the response marks
`estimated`; that module says which way it can be wrong and which term is
exact. `usage/counts-mom`'s previous month is the same helper at the month
boundary. It has its own router rather than living on `usage`, because
`usage.view` is billing data withheld from fleet managers and from Molly's own
role; it is gated on `fleet.view` and `drivers.read` and tagged `agent:fleet`
and `agent:driver_ops`.

Live fleet telematics (`endpoints/telematics.py`, `/carriers/{client_id}/telematics/*`:
`vehicles/locations`, `hos/clocks`, `hos/logs`, `dvirs`, `fault-codes`,
`assets/search`) are read-only GETs over `fleetmule_core.services.telematics_service`,
gated on `safety.view` and tagged `agent:safety` + `agent:fleet`. A carrier with no
Samsara/Motive integration gets 200 with `connected_providers: []` and a `hint`; a
provider that cannot be read (token missing a scope, outage) is a `warnings` entry
and `hint`, never a 500, and the other providers' rows still come back. `raw`
vendor payloads are never exposed on the agent surface (the Samsara driver roster
carries licence numbers). Locations and clocks are cached ~45 s per integration in
the core service. The router is mounted only when the pin carries the service
(`_TELEMATICS_IN_CORE` in `api.py`), so its tools stay out of the committed manifest
until the pin bump; the tests `importorskip` the service.

Compliance alert acknowledgments (ENG-776) need a note on every route
(`AlertAcknowledge` refuses a blank one; reopening keeps an optional one in
`AlertReopen`). The rules are fleetmule-core's — an expired dispatch-blocking
alert stays active when acknowledged, anything else is hidden for seven days or
until it gets worse — and `AlertRead` reports them per row as
`dispatch_blocking` and `hidden_until`, derived on every response, plus
`last_acknowledgment` (the newest noted one, loaded by `_alert_reads` for the
list and every acknowledge response). `POST /alerts/{id}/reacknowledge` is the
one-click re-acknowledgment with that note, untagged like the single
acknowledge: it copies somebody's note under the clicker's name. All of it is
behind `ACK_RULES_IN_CORE` until the pin carries the release; at the pin bump,
regenerate `docs/molly-query/COLUMN-REVIEW.md` (two new columns).

Pre-qualification questions (`/carriers/{client_id}/lead-prequal`) are
untagged: the wording every applicant is asked is a recruiter's call, and Molly
reads the answers on the candidate reads. `POST /public/apply/start` announces
each new lead (`candidate_lead_created`) to the hiring roles after the lead
commits, in a savepoint, so a failed notice never fails the lead.

Winter-chain driver outreach (`endpoints/chains_outreach.py`, ENG-805) asks each
unit's driver by SMS or email whether chains are on board and reads their reply.
fleetmule-core owns who is asked and what an answer means; this repo owns the
send and the ear. `driver_outreach_channel.send_to_driver` sends from the
carrier's default inbox as a normal conversation, linking the contact to the
driver — the reply is matched by that link — and it is registered with core at
app startup and in each worker, since Molly's scheduled runs can start an
outreach. The start route refuses (400/403) before anything is queued when the
Inbox cannot send on a requested channel or the caller's role may not, rather
than letting every driver come back `not_sent`. It sends nothing itself: it
records the batch and hands it to `tasks/chains_outreach.send_outreach`, because
one provider call per driver outlasts the agent surface's 30-second request
timeout long before the cap, and a timed-out call reads to Molly as a failure
while the messages go out anyway. If the hand-off fails, the route closes the
queued rows and answers 503 saying nothing was sent.
`events/listeners/chains_outreach_reply` enqueues `tasks/chains_outreach` only
for an incoming message with text from a driver with an open question — on
creation, or on the update that brings a call-back's transcript. Every incoming
message event still costs a session and up to four indexed lookups (message,
contact, sometimes conversation, then the open-question check); a sender with no
open question costs no task and no model call. The routes are tagged
`agent:fleet` alone, unlike the vehicles router: the fleet agent is the one
taught to use them, as `start_chains_outreach` and
`get_chains_outreach_results`.

VIN decode answers at two paths and both are real. `vin_router` is mounted under prefix `/vehicles` and its route path repeats the segment, so the historical spelling is the doubled `/api/v1/vehicles/vehicles/vin-decode`; `/api/v1/vehicles/vin-decode` is registered alongside it as an alias for callers that write the URL by hand. Neither may be removed: the doubled one is what the committed agent tool manifest carries and `fleetmule-agents` consumes that manifest by pin, so it stays the only one in the OpenAPI schema — the alias is `include_in_schema=False` so the manifest sees one route rather than two tools for one call. When `fleetmule-agents` is next re-released off a regenerated manifest, the doubled path can become the alias and the tidy one the documented route.

Until ENG-643 only the doubled path existed and the tidy one 404'd, which is what stopped the add-vehicle form filling Model. It ran that way unnoticed because the caller treats a failed decode as "the card's own fields stand" — `fleetmule-platform-web` now says so in the scan banner, but a 404 here is still easy to miss from this side. There is no server span for it: the `http_request` structlog record is the only place in Logfire it appears, carrying `attributes->>'path'`, `status_code` and `user_agent`.

**The committed manifest can be legitimately ahead of the pin, and the PR gate
goes red for it.** `artifacts/agent_tool_manifest.json` is generated from the
live OpenAPI schema, so any enum value that arrives with a newer
`fleetmule-core` — a new `ScheduledTaskType`, say — is absent when the generator
runs at the current pin. A branch that lands the routes before the pin bump
therefore commits a manifest the gate cannot reproduce, and
"Verify agent tool manifest is up-to-date" fails until the bump lands. That red
check is the expected state for the window, **not** something to fix by
committing a regenerated manifest: doing so drops the new values, and the next
push to `main` after the pin bump regenerates them straight back, so the only
thing achieved is a manifest that was briefly wrong in the other direction. Fix
it by merging the pin bump, which is what the merge order in the PR says.
That holds for a value inside a route the pin already mounts, not for a route
mounted behind an `*_IN_CORE` flag: its entry must stay out of the committed
manifest until the pin carries it, because
`test_the_committed_marker_matches_the_live_schema_both_ways` looks every
committed tool up in the live schema and fails on one that is not mounted.

Routes carry `agent:*` tags (e.g. `agent:hiring`, `agent:driver_ops`) to classify them for per-domain sub-agents in `fleetmule-agent-tgbot`. `TagFilter` exposes a route to MCP if and only if it carries at least one `agent:*` tag — a route without one is invisible to sub-agents. Tags are set per router, so a handler that should not be a tool needs a router of its own: `vehicles.scan_router` (`POST /carriers/{client_id}/vehicles/scan-registration`, cab card → prefilled add-vehicle form) is mounted separately and untagged, because a multipart upload is only reachable from the orchestrator and a sub-agent cannot send one.

`document_exports.router` (`/carriers/{client_id}/documents/exports`) is untagged
for a different reason: it zips every stored file a carrier holds, by category,
and handing a model a link to the whole set is not a tool anyone has decided to
give it — its three operations are in `CRITICAL_OPERATION_IDS`. It is mounted
**before** `documents.router`, whose `/{document_id}` routes would otherwise
claim the `exports` segment. The zip is built by
`tasks/document_export.build_document_export` and downloaded from a presigned
URL, not streamed from the request: the web app authenticates with a bearer
header, so a streamed response could only arrive as an in-memory blob, and a
whole carrier's files are the size at which that tab dies. **One export runs at a
time, platform-wide**: the build holds a default-queue slot for up to half an
hour, and that queue is a two-slot worker shared with notifications and the
event relay. Job state is Redis-only (`services/document_export.py`) and
expires after 24 hours, with the zip; the hourly `sweep_document_exports` beat
deletes the objects under `document-exports/`. An active job older than the
slot's TTL reads as failed, since a lost message or a killed worker would
otherwise show "preparing" for the whole day.

`scheduled_tasks.brief_router` uses that same pattern as a **security**
boundary rather than a usability one, and the distinction matters. It carries
the daily brief's enable/disable route: the brief is seeded paused
because starting a recurring outbound message is a decision a human makes, the
tagged `scheduled_tasks.router` can toggle a system row's status, and the agent
acts *as the signed-in user* — so no permission check can separate them. Leaving
the tag off is the only mechanism that can.

That is half the gate. The other half is that **every write route on the tagged
router refuses `daily_brief`**, or the untagged one is not the only door:
`create_scheduled_task` (a second, non-system brief created active — the
uniqueness index does not stop it, it covers `is_system` rows only),
`update_scheduled_task` (resume the seeded row) and `trigger_scheduled_task` (a
one-off send to the carrier's Telegram groups, which the per-day dedup key does
not cover). `delete_scheduled_task` is already covered by its `is_system` guard.
`proactive_followup` carries the same three refusals for the same reason, and a
fourth write route added later needs a fourth — which is what
`test_every_write_route_the_agent_can_reach_refuses_the_brief` enumerates, so
the gap fails a test rather than going quiet in production. That sweep sends
`{"status": "active"}` and nothing else, deliberately: any second field is
refused by the generic `is_system` guard whatever the task type, so a sweep
sending one goes green without ever reaching the type's own refusal.

`compliance_reminders.router` is the third router on that pattern, mounted at
`/carriers/{client_id}/compliance-reminders` — its own prefix rather than a
path under `scheduled-tasks`, whose router already claims
`GET /{scheduled_task_id}` and would match a sibling path first and 422 on the
integer. It carries the `GET` and the `PUT` that switch a reminder on and set
its lead time, and the tagged router refuses `compliance_reminder` on *every*
write: `create_scheduled_task` (422), `update_scheduled_task` (403, with no
per-field carve-out — unlike the brief, a reminder's schedule comes from its
preset and its lead time has a route of its own) and `trigger_scheduled_task`
(403, an unsolicited send from a row the carrier left switched off, for which
no period dedup key has been claimed). `update_compliance_reminder` is also in
`CRITICAL_OPERATION_IDS`, which fails if an `agent:*` tag is ever added.

Both routes' `description=` strings keep every refusal inside the first 400
characters, because that is where the generated manifest truncates: a refusal
below the cut is read by no sub-agent, so the model retries a 403 it was never
told about. `test_every_refusal_survives_the_summary_truncation` reads them
back out of the committed manifest.

`agent_policy.read_router` / `write_router` (`/carriers/{client_id}/agent-policy`)
is the same boundary again, for the controls over the agent itself: the GET is
tagged `agent:settings` so Molly can explain her own limits, and `PUT`,
`/pause` and `/resume` are untagged so she cannot raise her own autonomy,
clear her own cap, or resume herself after somebody pressed stop. The untagged
writes are held by `CRITICAL_OPERATION_IDS`; both directions — writes untagged,
GET tagged — by `test_agent_policy.py`, which *calls* the writes rather than
reading their tags. The tagged door into the same policy is closed too:
`ClientSettingsUpdate` refuses an `agent` key with a 422 instead of letting
`extra="ignore"` answer 200 over a no-op.

**The policy is enforced only where agent actions are switched on.**
`src/middleware/agent_policy.py`, and the in-process `gate_action` in
`fleetmule_agents`, call `decide()` for Molly's writes on a carrier that
`governed_carriers()` (`src/api/agent_action.py`) names — the gate mounted,
fleetmule-core's `APP_AGENT_ACTIONS_ENABLED` on, the carrier allowlisted. Anywhere
else its levels, pause, shadow mode and caps change nothing she does, and
`enabled` stays the one live control, through the membership grant
`agent_runner` reads. `AgentPolicyRead.in_force` is computed from the same
function, and the GET's docstring tells the model to report limits as in force
only when it is true. `AgentPolicyRead.autonomy_lowered` names each capability
fm-core's trust loop lowered after repeat corrections *and that is still
lowered*, with when and how many, so a level that moved by itself does not read
as one somebody moved — and a carrier who has put it back is not told it is
still down. It is empty on a core that predates the loop, which the pin this
repo carries is, so it stays empty until that pin moves past the release
carrying `agent_policy.trust_loop`. The pause is the exception:
`agent_actions_on` says where it would hold, which is on any carrier agent
actions are switched on for, even while the policy is disabled — as both the
GET and `/pause` tell their readers.

Her service account is kept out of every surface built for people, and each
kind needs its own guard: lists and counts filter with `not_service_account()`
(`src/utils/service_accounts.py`, re-exported from `src.deps.rbac`), and the
routes that take a user id — assign and revoke a member role, add a conversation
member or assignee, set a recruiter — refuse it, since leaving her out of the
list does not stop a caller who already has her id. Core refuses the role changes
too; the routes are there so the refusal reads as a 400 rather than core's 403.

A failed identity lookup in `headless_run.resolve_molly_actor` fails the run
rather than falling back to the identity the runner resolved. Falling back would
widen authority on exactly the carrier that turned the policy on to narrow it.

**None of that is registered at a `fleetmule-core` pin that predates the
policy.** `api.py` checks `find_spec("fleetmule_core.services.agent_policy")`
and skips both routers when it is absent, so the app still boots; the tests
`importorskip` or carry `requires_agent_policy_core` from `tests/conftest.py`,
and `_PIN_WINDOW_OPERATION_IDS` in `tests/unit/test_mcp_critical_endpoint_exclusions.py`
names the roster entries allowed to be missing in that window, each with the
core module it waits for. The pin on `main` carries the policy, so the
routes register, those tests run, and the committed `agent_tool_manifest.json`
carries `get_agent_policy`. The guards now serve only a deploy on an older core:
remove the marker and its uses, and those `_PIN_WINDOW_OPERATION_IDS` entries,
once none runs one.

**Every agent-reachable write says which governed action it is.** An
`agent:*`-tagged write route declares
`openapi_extra=agent_action("order_mvr")` (`src/api/agent_action.py`), and
`scripts/generate_agent_tool_manifest.py` refuses to build while one lacks it,
so a write is classified on the PR that tags it. `NO_SIDE_EFFECT` is only for a
handler that writes nothing and sends nothing — a lookup sent as a POST, a
preview, a presigned URL; anything else takes a real type, and `other` (always
held for approval) when none fits. `test_agent_action_declarations.py` pins
that every write declares one and how the screening, messaging and payment
routes are classified.

**The same declaration says what the operation is for, and what an agent may
not send** (CA-01, CA-02). `agent_action("x", brief="…", params={…},
server_owned={…})` — or `agent_brief(...)` on a read — puts three more things
in `openapi_extra`, and the generator copies them into the manifest:

- `brief` is one line, at most 160 characters, and the list of every brief is
  what a sub-agent reads before it chooses a tool. A write's states what it
  changes, whether it messages someone or costs money, whether it can be undone,
  and what it is NOT for (`archive_driver` is not termination). A brief that
  only restates the tool name does not count.
- `params` describes a parameter or body field whose schema cannot: most body
  schemas live in `fleetmule-core`, so the route says it here. Say what format,
  units and which document or record a field belongs to (`license_expiry` is the
  CDL's, not the medical card's).
- `server_owned` names body fields the platform moves itself — the hiring step
  statuses, an archived or terminated `status`, `send_sms` on the application
  links. The manifest does not offer them, and `AgentInputMiddleware` answers an
  agent-originated call (one carrying the bot key) that sends one with a 422
  naming the field and the reason. The web app is never affected. Check the
  field against the code that writes it before listing it
  (`api/v1/agent_person_fields.py` records what each was checked against).

`generate_agent_tool_manifest.py` counts what is still missing per domain and
prints it every run; `--coverage [--domain hiring]` lists the operations and
parameters. While `BRIEFS_ENFORCED` / `PARAM_DESCRIPTIONS_ENFORCED` in that
script are `False` the gap is only reported (`test_agent_manifest_briefs.py`
xfails with the count); flip each when its count reaches zero and a missing one
fails the build. A declaration naming a field the operation does not take fails
the build at once.

`src/middleware/agent_policy.py` is what reads them. It governs a write only
when it carries `X-Bot-Api-Key` — the Tier-2 tools, the headless runners and the
MCP proxy's in-process calls — to a route with a declared action, on a carrier
fleetmule-core's `APP_AGENT_ACTIONS_ENABLED` and
`APP_AGENT_ACTIONS_CARRIER_ALLOWLIST` let through (off and empty by default).
Those checks read no body and run no query, and they run first: with the flag
off every request passes exactly as before. A person's bearer token is never
governed, and neither is a route with no carrier to consult (`/users/me/*`,
`/notifications/*`). A governed request is recorded and answered 409 (held for
approval, queued, or recorded only), 403 `AGENT_POLICY_DENIED` or 413 — or sent
on and settled from its response. A run names itself with
`X-Fleetmule-Agent-Source` — an unattended source such as `cron_agent` or
`event_agent` proposes for days, while a missing or unknown name is read
as chat and lapses in five minutes — and its author with
`X-Fleetmule-Requested-By`.

**Whose permission a governed request is held against** is the acting user's,
except for an unattended run acting as Molly: her own role is thin (no
`hiring.manage`, `settings.manage`, `automations.manage`), so judged as herself
every Tier-B write would be a 403 instead of a proposal. There the human named in
`X-Fleetmule-Requested-By` is asked (`_requester`) and recorded as
`requested_by_user_id`. That header is the bot key holder's to write, so it is
honoured **only** when the acting user is the Molly service identity (flag and
address, as core's `get_molly_user` matches her) and **only** for a named user who
is active, not a service account, and holds a role on *this* carrier; from anyone
else, or for anyone else, it is ignored and the acting user is the requester. It
lends no authority: the row is proposed, and the approver's own RBAC governs the
replay. A request with no valid requester from Molly is still the 403 Molly's role
gives (P4R-37 changes that for system triggers, which have no requester).
`Molly.run_unattended` then ends a run `Proposed` from the approval cards the run
produced (it collects the `action_id` of every card the held writes drew, through
`deps.action_card_callback`), not from what the model wrote and not from a query
over `agent_actions` rows.

`agent_actions.read_router` / `write_router` (`/carriers/{client_id}/agent-actions`)
is the tag boundary again: the listing and detail are tagged `agent:tasks` so
Molly can say what is waiting on a person, while approve, reject, undo and
feedback are untagged and held by `CRITICAL_OPERATION_IDS`;
`/users/me/agent-approvals/count` is untagged too. Undo and feedback are an
approver's whoever asked — `service.can_undo`, which also computes each row's
`can_undo` — and answer 403 to anyone else. Approving enqueues
`tasks/agent_actions.execute_agent_action`, which replays the held request
in-process as the approver (`services/agent_actions/executors.py`) — their
permissions and the route's own audit apply — and records the outcome as
Molly's. Scheduled-task writes are the exception to "controls are untagged":
they stay tagged so Molly can still author automations, and declare
`create_automation`, which is Tier B and so always held for a person wherever
the policy is on.

The approval surfaces hang off the same routers. `/users/me/agent-approvals`
lists, untagged, the proposals `/count` counts across the caller's carriers.
Each row's `can_give_feedback` is `service.can_undo` without the reversal.
Every change a person could be looking at is published once it has committed —
a proposal, and the outcome of a write the policy let through, from the
middleware; a decision or undo from the write routes; any other run's outcome
and a lapse from the workers — on `events.types.AgentEventType`,
which `uc_ws` forwards filtered by `carrier_id` like the UnifiedChat events.
The payload is ids and a status, and the browser refetches. A run somebody
approved tells whoever asked for it how it went. A proposal notification reaches
Telegram with Approve and Reject buttons (`notification_dispatch`), which the
bot decides as the person who pressed. Web chat streams a `data-action-card`
for a held write and stores it in the assistant message's `attachments` with
`kind: agent_action`, returned apart as `MessageRead.action_cards`. All of it
waits on a core release after agent actions: `APPROVAL_SURFACES_IN_CORE` keeps
publishing off and the listing unmounted before it, and `tests/conftest.py`
carries `requires_approval_surfaces_core`.

**None of that is mounted at a `fleetmule-core` pin without agent actions**,
the same window as the policy's: `AGENT_ACTIONS_IN_CORE` in
`src/api/agent_action.py` guards the middleware, the routers and the two beats,
`tests/conftest.py` carries the same check, and
`_PIN_WINDOW_OPERATION_IDS` names the roster entries allowed to be
missing. The declarations are plain strings and are live either way. A manifest
built at a pin that predates the policy's taxonomy carries each write's
`action_type` but no `risk_tier`. The pin on `main` carries both, so
all of it is live and the committed manifest carries `risk_tier` on every
write entry.

`agent_activity.read_router` (`/carriers/{client_id}/agent-activity`, and
`/summary` for the counts) is the "Molly did this" feed: tagged `agent:tasks`,
and reads only. What counts as one item is fleetmule-core's
`agent_activity_service`, which arrives in a core release after the approval
surfaces; until the pin moves, `AGENT_ACTIVITY_IN_CORE` leaves the router
unmounted and `tests/integration/test_agent_activity.py` skips, while
`tests/unit/test_agent_activity_adapter.py` runs the router against a stand-in
service so this repo's half still runs at the pin. The router adds what the
reader may do about each agent action — `null` on every other kind — through
the same `action_affordances` the agent-action routes use, which offers no
decision on a proposal past its deadline before anything records the lapse —
approving it would answer 410. Nor does the feed show anyone what their own
routes hide: no tasks without `tasks.view`, and without `tasks.delete` only the
Molly tasks they created or are assigned to; no inbox triage without
`autopilot.view`; no runs without `automations.view` — core's
`reader_visibility`, which the digest reads too, or on a core without it the
router's copy of that rule, which `test_agent_activity_adapter.py` holds equal
to core's; either builds a `Visibility` no read defaults. Each page and summary
names what that left out in
`hidden`, so an empty feed is not read as Molly having done nothing. The
activity log marks Molly's entries with `performed_by_agent`: the ones written
under her name with no user behind them — `audit_service.record_agent`'s,
which also carry `agent_action_id`, and the task sweeps' — and the ones her
service account wrote while an unattended run acted as her, which read under
her name rather than her account's address. Both are computed on
`ActivityLogRead`, so the browser never matches on the actor's name; the
validator keeps a flag already set, because building `ActivityLogPage` from the
items validates each one again, without the context the service accounts
arrive in. Her actor name and `users.is_service` are looked up rather than
imported, so the log still boots on a core that predates them, and marks
nothing as hers there.

Molly's per-user digest is fleetmule-core's `agent_digest`, run from here.
Nothing is built or sent until `APP_AGENT_DIGESTS_ENABLED` is on — off by
default, because on, everyone who may approve Molly's requests is emailed a
digest daily unless they chose otherwise. The carrier-wide daily brief is
unchanged by it: the digest replaces that brief only for the people who get
one, and today that is the approvers alone.
`tasks/agent_digests.send_agent_digests` is an hourly beat at minute five on the
default queue (`AGENT_QUEUE_EXCEPTIONS`): core builds and records every digest
due that hour — the row goes in before anything is sent, and its unique index
keeps each digest to one, so the Redis lock around the pass only saves work —
and the pass delivers each as a `molly_digest` notification, in the app and by
email or Telegram as the person's preferences say. With `APP_DIGEST_LLM_POLISH`
on, each goes instead to `polish_agent_digest`, which `AGENT_TASK_GLOBS` routes
to `APP_AGENT_QUEUE_NAME`, so turn it on only where a worker consumes that
queue. It rewrites the list into a few sentences with the orchestrator's model chain
(built fresh, as outcomes `Done` / `NeedsHuman`) and a local reply-seeking
guard (`_looks_interactive`, in the digest module), then refuses a
question mark or a reply-seeking phrase wherever it sits, `[SUB_AGENT_` or
`[ERROR:`, and anything longer than a summary; a refusal, a failed model call, a
carrier out of credit, or a digest too near `POLISH_GRACE` for a rewrite to
land in time sends the list. A digest still pending after `POLISH_GRACE` is sent
as its list by the next pass, and core's row lock means that and a rewrite
never both send. `/users/me/digest-preferences` is tagged `agent:user_prefs`
like the notification preferences: a `PUT` changes only the fields it names, a
null returns one to its default, and naming none is a 422. The digest itself,
`GET /users/me/agent-digests/{id}`, is untagged, because opening it records its
click-through (`opened_at`), and it answers 404 to anyone but its reader, and to
a reader no longer at its carrier; the socket sends `agent.digest.ready` to that
reader alone. None of it is mounted or scheduled at a core pin without the
digest (`AGENT_DIGEST_IN_CORE`), and the conftest marker is
`requires_agent_digest_core`.

Both headless runners — `agent_runner` and `event_agent_runner` — act as Molly's
service user instead of the identity they resolved (the creator, a trigger's
`run_as_user_id`, or the owner stand-in) **only on a carrier where she holds
`molly_agent`**, i.e. one that enabled the policy. Everywhere else each keeps
that identity, because acting as her without the membership would 403 every
tool call. `external_user_id` is the half that matters: it is what the REST
tools send back and what the bot-auth middleware turns into the JWT, so setting
`deps.user` alone would change the label and not the authority. The resolved
identity is recorded as `metadata.requested_by_user_id`; delivery targeting and
usage attribution do not change.

Wherever agent actions are switched on for a carrier — enabled or not, because
fm-core's `decide()` asks about the pause before it asks whether the policy is
on — a pause holds Molly's unattended runs as well as refusing her writes
(`pause_in_force()`, beside `policy_in_force()`). The workers decide that from
the same `APP_AGENT_ACTIONS_ENABLED` and `APP_AGENT_ACTIONS_CARRIER_ALLOWLIST`
the API reads, so their environment has to carry the same values: without
them a pause still refuses her writes at the API, but her runs start anyway.
`poll_due_tasks` leaves a due `cron_agent` task due — no run row, `next_run_at`
untouched — so it runs once when she is resumed, and a one-time automation is
not spent while she is stopped. A held task comes back every pass, where it is
counted in the pass's `held` rather than logged on its own; a pass with nothing
else to run logs that at debug. A check that fails holds its carrier too,
inside its own savepoint so the rest of the pass still dispatches.
`event_trigger_dispatch` skips a trigger
that wakes the orchestrator rather than holding it: an event is not replayed
later, and a run created only to be refused would still count against the
trigger's daily cap. Both headless runners then ask
`headless_run.close_run_while_paused` before they mark a run running. It closes
one queued before the pause or started by hand during it — `failed`, finished
then, with no usage row — and closes it too when the check itself fails. A run
nobody ran — no start, or one instant as its start and its finish, which is how
every close of an unworked run leaves it — takes this instant as both; one a
worker had started keeps the times it recorded, and only running it again is
refused. Elsewhere a pause is
recorded and holds nothing, like every other limit the policy keeps; the
switched-on half of the check (`paused_policy()`, `src/api/agent_action.py`)
reads settings alone, so a carrier nothing governs costs no query. Anything a
person approves, before the pause or during it, still runs, and so does a
change held for quiet hours: nothing that executes an agent action asks about
the pause. Inbox Autopilot is
not governed by it — it has its own switches, described above — and neither are
the deterministic event handlers, which `assistant.event_agents_enabled`
switches, nor any scheduled automation but `cron_agent`: the daily brief and
proactive follow-ups keep their own settings.
**A paid MVR or PSP is refused when its licence number contradicts the CDL on
file** (ENG-952). fm-core's `verify_license_against_cdl` makes the call — every
MVR inside `hiring_service`, the PSP from `run-psp` itself, since that route
orders straight from the provider — and the five order routes answer it with
409 `license_mismatch` naming both numbers. `confirm_license_number=true` is
how a person orders anyway; the routes' lead paragraphs tell the agent to ask
first, and `test_license_confirmation_manifest.py` reads that back out of the
committed manifest for every entry declaring `order_mvr` or `order_psp`. The
check reads only what extraction already stored, so a CDL is read when it is
filed: `documents/upload` queues `tasks/cdl_extraction` for a CDL Front/Back it
files without `use_ai`, and the agents layer queues the same task by name
through fm-core's `enqueue_cdl_read` (the contract is pinned in
`test_cdl_extraction_on_upload.py`). The daily backfill reads CDLs before
anything else, as the backstop for a door that queues nothing. The check is
behind `_LICENSE_CHECK_IN_CORE` until the pin carries it; the reads are live.
A misread CDL is fixed at the source rather than confirmed past on every
order: `PATCH /carriers/{client_id}/documents/{document_id}/cdl-license-number`
(`documents.cdl_correction_router`, `documents.upload`) calls fm-core's
`correct_cdl_license_number`, and answers 503 on a core without it. It is
**untagged and in `CRITICAL_OPERATION_IDS`**: it rewrites the number the
check compares against, so a model able to call it could settle a mismatch by
making the CDL agree with the order — silently and for every order after,
where `confirm_license_number` waives one order, on that order.

### Portal logins — the one value that must never reach a model

A carrier's state-permit-portal password is the one piece of its data Molly may
talk about and must never see. She opens a short-lived single-use setup through
a Tier-1 tool in `fleetmule-agents`, and the *surface* collects the secret out
of band: the Telegram bot steps in front of the model for one message, and web
chat streams a `data-credential-prompt` carrying a link to
`/api/v1/public/portal-login/{token}` — `src/api/v1/endpoints/public_portal_login.py`,
this repo's half. Both end in `portal_login_service.submit_secrets`, which is
the only door into the vault from either.

Three things here are load-bearing:

- **The public router is deliberately untagged**, because its request body
  carries the password. `tests/unit/test_agent_credential_exposure.py` is what
  makes that structural rather than remembered: it sweeps every agent-tagged
  route's body, response and params for `ClientCredential`'s own secret columns
  *and* for names that merely read as a secret, so the next credential route
  anyone tags turns CI red without them having heard of that file. It carries
  its own proof that it bites, driven through the real `get_credential` route.
  The vocabulary comes from `fleetmule_core.constants.credential_secrets` — the
  same set `fleetmule-agents` runs over the shipped manifest, so the two sides
  of the boundary cannot drift apart.
- **The failure wording is a security decision.** Every token that does not
  *resolve* — expired, used, cancelled, never-existed, past the attempt cap, or
  belonging to a deleted carrier — answers one 404 with one message: a distinct
  code would confirm to somebody holding a guessed string that the token was
  real. A 422 is the opposite case and says more, because the token already
  resolved: the attempt that reaches the cap says so there, rather than leaving
  the caller to find out on a retry whose one outcome is the 404.
- **`resolve_permit_credential` is half of a pair.** `src/services/permit_credential_service.py`
  reads the row the portal signs in with; `portal_login_service.writable_credential`
  in core picks the row a rotation writes. Neither repo can call the other's, so
  `tests/unit/test_portal_login_resolution_agrees.py` is the seam — if the two
  ever pick differently, a rotation writes one row while the portal keeps using
  another and the login silently stays broken. The one deliberate divergence (a
  blank seeded shell) is asserted there too, so a reader does not find it later
  and read it as the bug.

Mounted behind `_PORTAL_LOGIN_IN_CORE` in `api.py`, the same pin-window shape as
the agent policy above; `tests/conftest.py` carries `requires_portal_login_core`.

Service accounts (`users.is_service`, today only Molly) are refused at **every
route that issues a credential** — password login and its 2FA step, the Google
callback, forgot-password and the reset link, the admin password reset and 2FA
setup — and answered like an unknown account
wherever a distinct response would confirm one exists. They are **not** refused
in JWT resolution (`get_current_user`, `authenticate_request`): Molly's runs
authenticate through a token minted for her id, so a refusal there switches off
every unattended run while looking exactly like hardening. The admin reset is
the one that matters most — a password set there is what the plain login route
would otherwise accept. Each check reads `getattr(user, "is_service", False)`
because the pinned core may predate the column;
`test_service_account_credentials.py` covers both sides and skips until it
exists.

Sign-in attempts are counted per account in Redis (`services/login_throttle.py`,
ENG-1021): passwords per typed address — registered or not, so the lock says
nothing about which addresses exist — and 2FA codes per user. Each attempt is
counted by one atomic `INCR` *before* it is checked, so a parallel burst cannot
slip past the limit. After `LOGIN_FAILURE_LIMIT` attempts without a success
inside `LOGIN_FAILURE_WINDOW_SECONDS`, `/auth/login` and `/auth/login/verify`
answer 429 with `Retry-After` without checking anything. A success clears the
count, and so does either password reset (self-service or admin), for both the
password and the 2FA lock (`clear_account`): a locked-out person resets and must
be able to sign in at once. Anyone can lock an address
for a window by guessing at it; that is the price of a lock that ignores the
caller's IP. The slowapi limit beside it is per IP and per process, and the IP
is only as good as `X-Forwarded-For`, which a client controls while
`PROXY_TRUSTED_HOSTS` is `"*"`; production should set it to the load balancer's
subnets. Redis down lets sign-in through. The suite never reaches a real Redis:
the autouse `login_throttle_store` fixture replaces it.

People *counted* rather than authenticated need the same care: the members
list, the usage page's team-members seat count, and the admin carrier and
hierarchy views each join `users` and filter with `not_service_account()` from
`src/deps/rbac.py`, so enabling Molly neither lists her as a colleague nor
spends a seat. A new query over `user_carrier_roles` that means "people" does
the same. Nor is she invited like one: both invite routes refuse her address,
and they and the member-role route refuse to give a person `molly_agent`.

**Joining a carrier is an invitation the person accepts** (ENG-1024). Both
invite routes — `POST /carriers/{carrier_id}/members/invite` and
`POST /carriers/{client_id}/users/invite` — go through
`member_invites.send_invite`, which stores a fleetmule-core `CarrierInvite` and
emails a single-use link to `/invite/{token}` on the web app; nothing happens
to any account until it is opened. The answer (`CarrierInviteRead`) is the same
whether or not the address has an account, so inviting cannot be used to learn
who is registered. A signed-in account accepts through
`POST /invites/{token}/accept` as the invited address; an address with no
account chooses its name and password on `POST /public/invites/{token}/accept-new`
and then signs in through `/auth/login` like anyone else. Both token paths are
in `_SECRET_PATH_SEGMENTS`. List, resend and withdraw live at
`/carriers/{carrier_id}/members/invites`. Every route here is untagged and in
`CRITICAL_OPERATION_IDS`: giving someone access is a person's decision.
**No email carries a password** (ENG-1026): an account an admin creates gets a
seven-day set-password link (`services/account_links.py`, the reset flow's own
token), and `scripts/disable_temporary_passwords.py` switches off the temporary
passwords emailed before this and sends the same link.

Sign-in must not say which addresses are registered by *timing* either
(ENG-1029): every `/auth/login` branch with no hash to check — unknown address,
service account, Google-only account — spends one through
`security.spend_password_check`, and `/auth/forgot-password` sends its email as a
background task after the 202. A new branch on either route keeps that.

Google sign-in matches an account by email only when Google says
`email_verified` is `true`, and once an account carries a `google_id` only that
Google identity (`sub`) signs in to it (`db/crud/user.py::sync_user_with_db`,
ENG-1022). Nothing in the app clears a stored `google_id`, so someone who
replaces their Google account signs in with a password or a reset link.

`/auth/google/login?nonce=` stores the SPA's nonce in the session cookie, and the
callback echoes it into the `/auth/callback#…&nonce=` fragment beside `token` or
`mfa_token` (ENG-1071). It is echoed, never checked: fm-web accepts the token only
when the nonce matches the one it stored before the redirect, which is what stops
a callback URL carrying someone else's token from signing in whoever opens it. A
start without a nonce still signs in, so an older fm-web keeps working; the
pattern is base64url so the echo cannot add a fragment parameter.

`/auth/login/verify` refuses with `detail: {"code", "message"}`, and fm-web's 2FA
step branches on the code: `invalid_code` keeps the user on the step,
`mfa_session_expired` sends them back to the password. Renaming either moves
that user to the wrong step.

### A sent message's attributes are its sender's

The UnifiedChat send services store the `content_attributes` they are given, and
the platform later reads a message's attributes as its own word: the attachment
and recording proxies fetch the S3 keys, cached download URLs and recording URLs
named there — some with provider credentials — and return the bytes. So what a
sender may write is an allowlist, `SENDER_CONTENT_ATTRIBUTES` in
`src/schemas/uc_message.py`: `POST .../messages/` refuses any other key, and any
`message_type` but `outgoing` or `content_type` but `text`. A new key a sender
needs goes there; a new key the platform writes must not. An empty `sender_id`
marks a message that arrived from a provider — ingest leaves it unset, every send
path records the sender — which is how code tells the two kinds apart on rows
written before the allowlist existed.

Code that fetches what the attributes name still checks it, because rows
written before the allowlist carry whatever their sender wrote, and a new write
path is one forgotten check away from the same:

- **Provider credentials go only to the provider's own hosts.** The recording
  proxy and `RingCentralService.fetch_recording_media` check the URL
  (`calls/recording_auth.is_twilio_media_url`, `_is_own_media_url`) before
  attaching Basic auth or a bearer token. Without that check a message naming
  its own `call_recording_url` received the Twilio keys — the platform's, for
  an inbox with none of its own.
- **The inbox voice pipeline listens only where `sender_id is None`**
  (`conversation/voice_transcription.py`), for the recordings it fetches and
  for the transcription record it trusts.

### An id or key from a request body names this carrier's row, or nothing

`require_carrier_permission` authorises the carrier in the path and nothing
else. Any other id a body or query carries — a driver, document entity,
assignee, inbox, credential, service type, linked task entity, Telegram chat —
must be checked against that carrier before it is stored or acted on, with one
outside it answered like a missing one. The ENG-993 audit found the check
missing across many modules; a new id field gets it in the same PR.

S3 keys are the sharpest case: one bucket holds every carrier's files and a
presigned URL is minted for any key, so a body key is held to the carrier's
upload prefixes (`src/utils/s3_keys.py`), and the readers that hand a file back
refuse a stored key naming another carrier (`names_other_carrier`). Read-time
uses a deny rule, not the allowlist, because server-side writers file under
layouts with no carrier in them (`esign/agreements/{uuid}/…`).

A catch-all handler never puts the caught exception's text in a response.
`detail=f"Failed to ...: {exc}"` and `{"error": str(exc)}` sent SQL, bound
parameters and provider error text to the caller and to Molly — from the
FMCSA sync, the API key itself. Log the cause and return a fixed message. `tests/unit/test_no_exception_text_in_responses.py`
scans every route module and names its deliberate exceptions.

The Quest drug-test webhook is authenticated by its path:
`APP_QUEST_ESP__WEBHOOK_PATH` is set to `/api/v1/webhooks/quest/<token>`, fm-core
puts it in every order's ResponseURL, and prod and staging refuse the bare
default. Quest signs nothing, and a result names its candidate by
`{client_id}:{driver_id}`.
An order keeps the ResponseURL it was placed with, and the bare path is not
accepted as a second form (it is a public constant, so accepting it would undo
the token). Orders placed before the variable was set therefore get 404 from
the token path when their result arrives — and nothing here polls Quest for
them — so set it once those orders are drained, or record their results by hand.

### Webhooks

- **A Twilio webhook is validated against the token of the inbox it routes
  to, and only that inbox** (`src/utils/twilio_sig.py`): the inbox owning `To`
  for an inbound message or call; for a browser-SDK leg (`From` =
  `client:operator-{user}-{inbox}-{hex}`) the transport inbox of the inbox the
  identity names; for a recording callback, which carries no phone fields, the
  inbox of the call's message. Choosing from any number in the payload let a
  carrier sign with its own token an event addressed to the primary inbox
  (ENG-1043).
- **A browser leg's `MessageId` is the browser's word**: it is believed only
  for an outgoing `voice_call` message of the identity's inbox not yet bound to
  another call (`uc_webhook_calls._operator_call_message`). It picks the caller
  ID and receives the CallSid every later callback follows.
- **Parse a webhook body with `src/utils/webhook_body.json_object`**, and read
  nested objects through `as_dict`. `json.loads` raises `UnicodeDecodeError`, not
  `JSONDecodeError`, on bytes that are not UTF-8, and a JSON array or
  `"data": null` raised out of the first `.get` — each a 500. Samsara is the
  exception that acknowledges instead: past its signature check every answer is
  2xx, or Samsara disables the webhook.
- **Checkr, AccuSource and TazWorks deliveries are claimed once**
  (`src/utils/webhook_replay.py`, a week in Redis, keyed on Checkr's event id
  or the body's SHA-256); a repeat is acknowledged and does nothing. The
  delivery is deduped rather than the record's state because the manual
  refresh routes set the same fields without running the AI review. A delivery
  that raises releases its claim, so the provider's retry runs; Redis down
  processes it. The suite fakes the store (`webhook_replay_store`).
- **An AccuSource drug test is finished by its orders, not by an event**
  (`src/services/accusource_drug_tracking.py`). `drug_report_ready` fires
  when every drug order is Completed *or Cancelled* — a cancelled no-show
  sends it too, with a report URL and nothing saying which — so `reconcile`
  reads the orders (`GET /profile/{id}`) before moving the record:
  `results_ready` + PDF, or a cancelled outcome (status left alone, carrier
  told once, the card offers the reset). `drug_order_updates`, the drug
  vendor's collection/lab/MRO events, has **no `type`** and spells the ids
  `profileID`/`clientId`; the endpoint recognises it by shape. The webhooks,
  the half-hourly `accusource_drug_poll` (the backstop for a final webhook
  that never landed) and the card's refresh route all go through `reconcile`.
  An MVR profile ends the same way, so `final_report_ready` /
  `profile_complete` and `refresh-mvr` read the MVR order's own status first:
  a cancelled MVR is recorded as `cancelled` (`mark_mvr_cancelled`) instead of
  having its empty report attached and graded by the AI review, which could
  clear it.
- **Every webhook router carries `webhook_body_limit`** in `api.py`: 1 MiB, or
  25 MiB for the two inbound-email routes. `test_every_webhook_router_is_capped`
  fails on a new `/webhooks/` POST route without it.
- **Samsara's signed timestamp is compared, but only a future one is refused.**
  A late one is logged and processed: Samsara retries without saying it
  re-signs, a 401 counts toward disabling the webhook, and the never-pruned
  event-id store already makes a replay a no-op.

### MCP Server (src/mcp/)

A FastMCP server is mounted at `settings.MCP_PATH`. It exposes the FastAPI app's tool-eligible routes as MCP tools via `FastMCP.from_fastapi`. Two auth paths:
- **OAuth 2.1 (Claude, ChatGPT)** — enabled when `MCP_BASE_URL` is set; `GoogleProvider` with JWT signing key = `SECRET_KEY`. An authorization code goes only to a redirect URI matching `MCP_ALLOWED_CLIENT_REDIRECT_URIS` (Claude's and ChatGPT's callbacks, loopback for native clients), checked at `/register`, at `/authorize`, and for clients that skip registration. A new MCP client is refused at `/register` (`invalid_redirect_uri`) or `/authorize` (`invalid_request`) until its callback is added there (ENG-1065).
- **Bot API key (`fleetmule-agent-tgbot`)** — `BotApiKeyAuthMiddleware` converts `X-Bot-Api-Key` + `X-Telegram-User-Id` headers into signed synthetic JWTs that `BotTokenVerifier` accepts via FastMCP `MultiAuth`.

Middleware stack (outermost → innermost): `MCPRateLimitMiddleware` → `MCPOriginMiddleware` → `AudBindingMiddleware` → `BotApiKeyAuthMiddleware` → `MCPSessionClientBindingMiddleware` → MCP app. Ordering is load-bearing — see the comment block in `src/main.py:~400`. `aud` is inspected *before* bot_auth replaces the Authorization header with a synthetic JWT. Origin/aud/rate-limit/session-binding all have `off | log_only | enforce` modes gated by settings. RFC 8414/9728 `/.well-known/*` routes are inserted at the root of the parent app.

**Files over MCP go through `src/mcp/file_bridge.py`.** `from_fastapi` sends every tool call as JSON, so before it every `UploadFile` route on the surface read no form fields and answered 422 to external clients (ENG-962; Molly calls REST and was never affected). The bridge rewrites each multipart tool's file fields to take `{upload_id}` or `{content_base64, filename}`, and a request hook on the proxy's `httpx` client resolves them and re-encodes the call as multipart, so the routes themselves are unchanged and a new multipart route needs nothing here. `upload_id` comes from the native `create_upload_link` tool: a single-use link to `/api/v1/public/uploads/{token}` on this API (`endpoints/public_uploads.py`), bound to the MCP principal that minted it and staged in Redis (keyed on a SHA-256 of the token) and S3 under `mcp-uploads/`. A staged file is deleted once a call using it succeeds, and the hourly `sweep_mcp_uploads` beat deletes any past its link's hour. Inline content is capped at 256 KB because the model writes the base64 out itself, and one call's files at 50 MB in total, because the hook holds them in memory to re-encode them. The upload presigns and `record_task_attachment` are hidden from MCP (their REST routes and tags are unchanged): they hand a sandboxed client a storage host it cannot reach, and that host is ours to keep out of a customer's chat. A handler's docstring is its MCP tool description in full, so the upload routes keep storage and transport notes in comments.

The endpoint is served with `stateless_http=True`: no `Mcp-Session-Id` is issued, so no state is pinned to the process that served a request and a deploy no longer strands live connectors. Two consequences. GET (the server-initiated SSE stream) and DELETE (session teardown) are answered `405`, which is what the transport spec allows a server without sessions to do — a tool needing progress updates, subscriptions or SSE resumability would require revisiting this. And `MCPSessionClientBindingMiddleware` cannot reject anything on this surface regardless of its mode, since it keys on a session ID and a `client_id` that no request here carries; tenant separation on MCP comes from RBAC. See the "Scope" section of `src/mcp/session_binding.py`.

## Code Conventions

### Models and Services (from fleetmule-core)

All SQLModel table models and domain services live in the `fleetmule-core` package (`fleetmule_core`), not in this repo. Import them directly:

```python
from fleetmule_core.models.user import User, SystemRoleEnum
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.services import client_service, user_service
from fleetmule_core.db.session import get_db
```

Migrations also live in `fleetmule-core/alembic/`. Never add Alembic migrations here.

### Models
- Inherit `TimestampMixin, CRUDMixin, SQLModel, table=True`
- Active Record: `.save(db)`, `.find(db, id)`, `.delete(db)`, `.find_all(db)`
- Enums: use `CIEnum` from `fleetmule_core` (case-insensitive). Never redefine it.
- **CRITICAL — Adding new enum values:** `CIEnum` extends `StrEnum`, but SQLAlchemy creates **native PostgreSQL ENUM types** for them. Adding a new value to any `CIEnum` requires an Alembic migration in `fleetmule-core` with `ALTER TYPE <enum_name> ADD VALUE IF NOT EXISTS '<new_value>'`. Without this, PostgreSQL rejects the value at runtime. Tests pass because SQLite has no native enums — the bug only manifests on Postgres.
- PK: `id: int | None = Field(default=None, primary_key=True)`
- Timestamps: always `datetime.now(UTC)`, never `datetime.utcnow()`

### Foreign Keys
- Always use `sa_column=Column(sa.Integer, sa.ForeignKey("table.id", ondelete="CASCADE"), nullable=False, index=True)` pattern
- Do NOT use the string shorthand `foreign_key="table.id"` — it lacks ondelete/index control
- FK columns pointing to `users.id` must be `int` with `sa.Integer` (not `str`/`sa.String`)
- Always include `index=True` on FK columns

### Database
- Table names: plural lowercase (`users`, `clients`, `drivers`)
- Schema changes: Alembic migrations only, never `create_all()` in app code. All migrations live in `fleetmule-core/alembic/` — do not create migrations in this repo.
- All DB operations must be async
- Session uses `expire_on_commit=False` — objects remain usable after commit.
  **A rollback expires them anyway**, whatever that setting says, and a failed
  flush rolls back on its own. So once a write has raised, every ORM attribute
  is a reload rather than a read: `PendingRollbackError` until something rolls
  back, `MissingGreenlet` after. An `except` clause logging `client.id` or
  `vehicle.id` is the shape this bites — it raises from inside the handler, so
  the caller gets the *unhandled* 500 instead of the handled one and the line
  naming the cause never runs. Read the ids into locals **before** the write
  (`endpoints/vehicles.py`). Neither half of the obvious test catches it: a
  mocked service raising a plain error leaves the session healthy, and a
  patched logger never runs the real logging call.
  **Only `vehicles.py` is fixed.** The same shape — a `try` whose body writes
  through a service or commits, and an `except` logging an ORM attribute — is
  still live at roughly 45 sites in 10 files, `fleet_maintenance.py` (14),
  `tasks.py` (9) and `candidates.py` (8) worst. Whether each one bites depends
  on its service flushing before it raises, so the count is an upper bound, not
  a defect list. Reproduce with an AST walk over `endpoints/*.py` for
  `Try` nodes whose body contains `_service.<verb>` or `db.<verb>` for a
  writing verb (create/update/delete/add/save/commit/flush/record/…) and whose
  handlers read `.id`, `.client_id` or `.uuid` off a name other than the
  exception.
  Fixing them is its own change; do not fold it into a feature branch.

### Endpoints
- Use typed dependencies: `CurrentUser`, `ClientDep`, `DriverDep` (driver routes) / `CandidateDep` (candidate routes), `AsyncSessionDep`
- `CurrentUser` checks `is_active` — use it for all authenticated endpoints
- `CurrentAnyUser` skips active check — avoid unless specifically needed
- Carrier-tier permission gates: `dependencies=[Depends(require_carrier_permission("domain.action"))]`
- System-tier permission gates: `dependencies=[Depends(require_system_permission("system.key"))]`
- Both live in `src/deps/rbac.py`; they read from `fleetmule_core.rbac` services
- Partial updates: `model_dump(exclude_unset=True)` then `setattr` loop
- Nested routes: `/api/v1/carriers/{client_id}/drivers/{driver_id}`
- Tag each route with `agent:<domain>` where applicable so it appears on the MCP surface for the matching tgbot sub-agent. Routes without any `agent:*` tag are excluded automatically — that is the mechanism for keeping a specific handler off the agent tool surface.
- **An action whose body fields are all optional takes an optional body** —
  give the parameter a default (`data: ArchiveReason = ArchiveReason()`) when a
  bare call is a complete action: archive, reopen, complete, cancel. FastAPI
  makes a bare Pydantic parameter required even when nothing in it is, so the
  agent surface, which sends no body when the model has nothing for one, gets
  `422 {"loc": ["body"], "msg": "Field required"}` — seen in production on
  `archive_vehicle` and `start_inventory_fetch`. Partial updates and creates
  keep a required body: an update with no fields changes nothing, and a create
  with none makes an empty record. For those the generator writes
  `"x-body-required": true` beside `properties` in `parameters_json_schema`
  (it does so for every operation whose body is required), and a
  `fleetmule-agents` release that reads it refuses a call with no body field
  before sending it and names the fields — it never sends `{}`.
- **Every `{placeholder}` in a tagged route's path is a declared parameter, and
  no body field shares a parameter's name.** The manifest flattens body fields
  over parameters, so a clash strips the parameter's location and the agent
  tool files the value as a body field; an undeclared placeholder is never
  offered at all. Either way the tool cannot fill the URL and answers every call
  with an error before any request is sent, so
  `generate_agent_tool_manifest.py` refuses to build. `{client_id}` is exempt:
  `fleetmule-agents` fills it from the run's carrier.
- **A 5xx `detail` is fixed wording, never the caught exception's text.** Log
  the exception (`exc_info=True`) and answer with what failed: a driver error's
  message carries the SQL statement and its parameters, and a provider SDK's
  carries its response. `tests/unit/test_no_exception_text_in_5xx.py` walks
  `src/` and fails on an f-string, `str()`/`repr()` or bare name of an
  `except ... as` variable in a 5xx `HTTPException` detail.
- **What a request that cannot be served answers lives in `src/api/errors.py`**,
  wired in `main.py`: an integer path id outside int4 is a 422 before any
  route dependency runs (the carrier gate included, which reads `client_id`
  from the raw path); a value the database refuses (NUL byte, overflow,
  malformed number) is a 400 — under asyncpg that arrives as a plain
  `DBAPIError` with SQLSTATE class `22`, never as `sqlalchemy.exc.DataError`,
  so the handler classifies by SQLSTATE; anything unhandled is logged through structlog,
  so its traceback reaches Logfire, and answers `{"detail": "Internal server
  error", "request_id": ...}`. A new `BIGINT` key taken from a path would need
  the bound widened for that route.
- **Bound every free-text query or path parameter and every `limit`**
  (`max_length`, `ge`/`le`) — an unbounded one reaches an `ILIKE` or a provider
  call at whatever size the caller sends.

- **An upload route reads its file through `src/utils/uploads.read_upload`**,
  never `await file.read()`: it refuses on the declared size before reading,
  reads one byte past the limit and no further, and refuses an empty file. The
  vision model 500s on bytes that are not an image or PDF, so a scan route
  either checks them first (the CDL and applicant scans through
  `require_scannable`, the registration scan with its own allowlist) or maps
  the model's failure to a 502 (the incident scan). Every request body is
  capped at `APP_MAX_REQUEST_BODY_BYTES` (110 MiB) by
  `middleware/body_size.py`; routes keep their own smaller limits (ENG-1041).
- **A stored file's key carries a `uuid` segment**, so a second upload with the
  same name cannot overwrite the object an earlier row points at, and its name
  and type go through `sanitize_filename` / `storable_mime_type`, which fit the
  `filename` (255) and `mime_type` (100) columns. **An `s3_key` taken from a
  request is checked before it is stored and again before it is presigned** —
  `is_carrier_s3_key` (`src/utils/s3_keys.py`) for carrier files,
  `services/esign_storage_keys.py` for eSign templates and their attachments. A document file's
  download also admits what the server itself files: `documents/generated/{id}/`,
  `permits/{id}/` and `esign/agreements/{uuid}/…` (owned by the agreement's
  `client_id`); a new server-side writer of `EntityDocumentFile` under another
  prefix must be added to `may_download_document_key`.

### Schemas
- Naming: `{Model}Create`, `{Model}Update`, `{Model}Read` in `src/schemas/`
- Update schemas use `ConfigDict(extra="ignore")` to silently drop unknown fields
- Keep separate from SQLModel table models

### RBAC v2

**System tier:** System roles (`super_admin`, `admin`, `manager`, `user`) are stored denormalized on `users.system_role` (the `user.role` attribute). **These roles no longer bypass carrier-permission checks** — all users must have explicit `user_carrier_roles` membership to reach carrier-scoped (`carrier_id IS NOT NULL`) data. The one residual admin privilege is in UnifiedChat: `super_admin`/`admin` can additionally see `carrier_id IS NULL` rows (the platform primary inbox) via `get_uc_carrier_scope().include_null`. Use inline `user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)` checks where needed — do NOT add new shim helpers like the dropped `has_admin_role`.

**Carrier tier:** Carrier roles (`carrier_owner`, `carrier_admin`, `recruiter`, `driver_ops`, `fleet_manager`, `viewer`) are rows in `user_carrier_roles` and govern per-carrier access. There is no legacy `UserClientMembership` or `UserRoleAssignment` — those models are gone. Carrier role membership is enforced by `fleetmule_core.rbac.carrier_role_service.has_carrier_permission`.

See [`docs/rbac-v2/policy.md`](../../docs/rbac-v2/policy.md) for the full policy including permission key namespaces, data migration map, and per-request cache contract.

**How to add a new permission:**
1. Add the permission key to `_CARRIER_PERMISSIONS` or `_SYSTEM_PERMISSIONS` in `fleetmule-core/src/fleetmule_core/rbac/seed.py`.
2. Assign it to the appropriate roles in `_CARRIER_ROLE_PERMISSIONS` or `_SYSTEM_ROLE_PERMISSIONS` in the same file.
3. Gate the endpoint: `dependencies=[Depends(require_carrier_permission("domain.action"))]` or `dependencies=[Depends(require_system_permission("system.key"))]` (both in `src/deps/rbac.py`).
4. Add an integration test asserting 403 for unpermissioned roles and 200/201 for the expected roles.
5. Update `docs/rbac-v2/policy.md` if the new key introduces a new namespace or permission category.

### Audit log
- The audit log (`audit_logs`, the admin Audit Log page and each carrier's Activity Log) has two writers: `audit_service.record` calls, and `AuditMiddleware`'s fallback, which writes a generic entry for a successful write under `/api/v1/carriers` that recorded none itself. **A write route outside `/api/v1/carriers` is invisible to the middleware** and must call `audit_service.record` itself: `/admin/users*` and the global template library (`/esign/global-templates`, `/document-templates`) recorded nothing at all until ENG-999. `record` commits, so call it in place of the route's own commit and the entry lands with the change or not at all.
- Prefer an explicit entry where the URL cannot say what happened — who lost access when a carrier is archived, the previous owner on a transfer. Read generically, a path's last segment becomes the action (`archive.created`), so a carrier-nested route whose last segment is not its resource needs an `_SPECIAL_ACTIONS` row or its own `record` call.

### Logging
- Use `structlog.get_logger()` throughout — JSON in prod, colored console in dev
- User context auto-bound via `structlog.contextvars.bind_contextvars()` in auth dependencies
- The auth routes log what was *typed* as `email_hash=security.email_fingerprint(...)`, never the raw value — it is sometimes a password pasted into the wrong box — and a failed send logs `error_type`, not the provider's text, which quotes the recipient.
- A route that authenticates with a token in its path needs an entry in `_SECRET_PATH_SEGMENTS` (`src/middleware/logging_middleware.py`), or the access log writes a working credential in plaintext. Logfire does not catch what this misses: `telemetry.logfire_defaults` exempts `path` from its scrubber in the API process (ENG-1034), so sign-in routes are readable there, and a bare path reaches it exactly as redacted here. `TestEveryTokenRouteIsRedacted` fails on a credential path parameter that comes out unredacted, on a parameter named like a credential that nobody has classified, and on a rule that redacts anything but a credential.
- That list has a second reader. `tests/unit/test_public_routes_are_keyed.py` treats a path `redact_path` redacts as a path carrying a credential, and so as proof that the public route holding it is reachable only by someone who has one. Every `/api/v1/public/` route must be either that or named in `_KEYED_ON_NOTHING` because it reads no stored record — `apply/config` and `process-media` are the two. Deleting a `_SECRET_PATH_SEGMENTS` entry therefore reds two tests, and the second one is the one that matters: `GET /public/telegram/session/{telegram_chat_id}` was keyed on a Telegram chat id and returned the driver's `application_token` to anyone who could name one (ENG-840).
- uvicorn's access line and slowapi's rate-limit warning log the path through loggers of their own. `RedactLoggedPaths`, installed by `setup_global_logging`, redacts them the same way and withholds the query string; a library found logging a request path joins `_PATH_LOGGING_LIBRARIES`.
- Outbound URLs are credentials too: the Telegram Bot API carries the bot token in its path and FMCSA its `webKey` in the query. `setup_global_logging` holds `_URL_LOGGING_LIBRARIES` (`httpx`, `httpcore` and the 2.x `httpx2` / `httpcore2`, which are not children of `httpx`) at WARNING in every environment, and every handler it installs renders through `RedactingProcessorFormatter`, which replaces bot tokens and the values of the credential query parameters in `_CREDENTIAL_PARAMS` in the finished line, tracebacks included. Send a secret in a header or form body, never a query string (ENG-1076).

### Comparing secrets

Never call `hmac.compare_digest` on two `str`. It raises `TypeError` unless both
are ASCII, and one side is always something a caller wrote — a header, a webhook
signature, the plus-tag of an address someone emailed — so a single byte above
0x7F turns "wrong credential" into a 500 out of an auth check.
`src/utils/secret_compare.py::secrets_equal` compares the UTF-8 encodings
instead — with `surrogatepass`, because plain `encode()` raises on a lone
surrogate and `json.loads` makes one from a literal `\ud800`, so simplifying
that away just trades one exception for another — and treats an absent or empty
half as never equal.
`TestNoOneReintroducesTheStringComparison` walks `src/` and fails on any
`compare_digest` call whose arguments are not plainly bytes, so a thirteenth
call site cannot be written the way the first twelve were. Keep the helper
here rather than importing one from `fleetmule-core`: this repo consumes that
package by pinned release, so the import would land days after the fix.

### LLM models

A job that makes a single model call asks `fleetmule_core.services.llm_models.profile_model("<profile>")` for its model — `analysis`, `classifier`, `call_summary`, `transcription`, `claim_analysis`, `overlay`, and so on — and never constructs a `GoogleModel`/`AnthropicModel`/`genai.Client`; `tests/unit/test_model_factory_adoption.py` greps `src/` for it. The chain, fallbacks, temperature, thinking budget and timeout belong to the profile (`fleetmule_agents/core/model_profiles.py`, overridable per deployment under `model_profiles` in `APP_AGENTS_CONFIG`), not to the call site. Workers that wrap their own legs use the public `fleetmule_agents.build_model_leg`, never the private `_build_single_model`. **The `model_spec` you record is the model that answered** — `answering_model_spec(result, default)` from `fleetmule_core.services.usage.llm_usage` — never the configured one: after a fallback they differ, and so does the price. Headless runs carry it on `HeadlessRunResult.model_spec` / `telemetry["model_spec"]`.

### Linting (Ruff)
- Line length: 88, target: py312
- Basic linting enough
- Ignored rules: E501 (line length), B008 (function call default — needed for `Depends()`), C901 (complexity)

## Testing Conventions

- **Fixtures** (`tests/conftest.py`): `db` (auto-rollback), `client` (AsyncClient), `test_user`/`admin_user`/`super_admin_user`, `test_token`/`admin_token`/`super_admin_token`
- **Carrier access in tests**: since there is no admin bypass, tests that use `admin_token` on carrier-scoped endpoints must give `admin_user` explicit carrier membership via `give_carrier_access(db, admin_user, carrier)` (from `tests/conftest.py`) or `auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)` (from `fleetmule_core.rbac.carrier_role_service`).
- **Permission-denial tests**: tests that assert 403 should NOT give the requesting user a carrier role. Use a separate helper or create a fresh user without `auto_assign_carrier_owner`.
- **Organization**: class-based by endpoint (`TestClientsListEndpoint`)
- **Naming**: `test_<action>_<condition>_<expected_result>`
- **Async**: all tests are async (asyncio_mode = "auto")
- **Isolation**: function-scoped DB session with transaction rollback
- **DB**: in-memory SQLite for tests (configured in test_settings fixture)

## Git Conventions

Commit format: `emoji type(scope): description`

- `✨ feat(scope):` — new feature
- `🐛 fix(scope):` — bug fix
- `💡 refactor(scope):` — refactoring
- `🧪 test(scope):` — tests
- `📝 docs(scope):` — documentation

## Known Issues

`issues_today.x.md` holds a codebase audit (29 findings). Note the file is dated and may be partially stale — verify against current source before citing.
