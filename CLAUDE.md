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

Two task modules run the Molly orchestrator headlessly, and both bootstrap it through `src/workers/agent_support.py` (workers never run the FastAPI lifespan, so agents are configured lazily on first use and run models are built fresh per task rather than from the process cache):

- `tasks/agent_runner.py` — scheduled `cron_agent` automations, tracked in `scheduled_task_runs`.
- `tasks/background_agent.py` — ad-hoc long jobs Molly routes off an interactive chat turn via `start_background_task`. Job state is Redis-only (`src/services/chat/background_tasks.py`); the result is delivered back into the originating conversation as an assistant message plus a notification. A job found already `running` is re-run, not skipped: one job is carried by one Celery message and the hard time limit sits under the broker's redelivery window, so redelivery means the previous worker died.

Routing lives in `app.conf.task_routes` (`celery_app.py`). Browser work goes to
`permits` / `clearinghouse`; everything else defaults to `celery`. Two rules hold
there, and both fail silently when broken:

- **A task routed to a queue no worker consumes is accepted and then sits in the
  broker.** Nothing raises, nothing retries, and no metric moves — it simply
  never runs until something subscribes. `APP_AGENT_QUEUE_NAME` (default
  `celery`) is what moves the agent families — `AGENT_TASK_GLOBS`:
  `agent_runner`, `background_agent`, `autopilot` — onto a dedicated queue, and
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
  device the permit sweepers and the permit-health orchestrator use.
  `tests/workers/test_agent_queue_routing.py` and `test_permit_sweeper_routing.py`
  hold both rules.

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

Resource-specific dependencies (`DriverDep`, `VehicleDep`, `DocumentDep`, `TaskDep`, etc.) validate that the resource belongs to the client and handle 404s.

### Request Flow

1. Middleware (execution order, outermost → innermost): `RBACCacheMiddleware` → `ProxyHeadersMiddleware` → `RequestIDMiddleware` → `AccessLogMiddleware` → `CORSMiddleware` → `SessionMiddleware`. `RBACCacheMiddleware` provides a per-request RBAC permission cache (see `docs/rbac-v2/policy.md`).
2. Dependency injection: `AsyncSessionDep` (DB session), `CurrentUser` (JWT → active user), `ClientDep` (tenant validation)
3. Permission check: `require_carrier_permission("key")` or `require_system_permission("system.key")` on route `dependencies=[]`
4. No admin bypass: **all users including `super_admin`/`admin` must have explicit `user_carrier_roles` membership** for the carrier. There is no automatic bypass — admins get access by being assigned `carrier_owner` via `auto_assign_carrier_owner()` or equivalent.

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

### Settings (src/settings/)

`Settings` inherits from `InfraSettings`, `ThirdPartySettings`, `ChatSettings`, `SecuritySettings`, `BaseSettings`. Loaded from `.env` with prefix `APP_` and nested delimiter `__`. Singleton via `@lru_cache` on `get_settings()`; `prod` env forces `DEBUG=False`, `LOG_LEVEL=INFO`, `ENABLE_DOCS=False`.

### Route Hierarchy (src/api/v1/api.py)

Top-level: `/auth`, `/users`, `/admin`, `/notifications`, `/public`, `/webhooks`, `/research`, `/document-templates`, `/vehicles/vehicles/vin-decode`, `/esign` (global), `/twilio`
Carrier-nested: `/carriers/{client_id}/{drivers,candidates,documents,esign,vehicles,tasks,compliance,credentials,insurance-contacts,scheduled-tasks,search,users,bot-groups,bot-dms}`
Deep-nested: `/carriers/{client_id}/vehicles/{vehicle_id}/pm-schedules`, `/carriers/{client_id}/candidates/{driver_id}/pev`
UnifiedChat: `/unifiedchat/{conversations,contacts,inboxes,messages,attachments,ws}` + `/unifiedchat/webhooks/{telegram,agentmail,sms,calls}`
Chat (mounted directly on `app`, not under `api_router`): `/api/v1/carriers/{client_id}/chat/conversations`, `/api/v1/chat`, `/api/v1/users/me/...` (preferences)

VIN decode really is served at `/api/v1/vehicles/vehicles/vin-decode`: `vin_router` is mounted under prefix `/vehicles` and its route path repeats the segment. The doubled path is what the committed agent tool manifest carries, so a client that calls the tidier `/api/v1/vehicles/vin-decode` gets a 404 — and straightening it would break the pinned manifest until `fleetmule-agents` is re-released.

Routes carry `agent:*` tags (e.g. `agent:hiring`, `agent:driver_ops`) to classify them for per-domain sub-agents in `fleetmule-agent-tgbot`. `TagFilter` exposes a route to MCP if and only if it carries at least one `agent:*` tag — a route without one is invisible to sub-agents. Tags are set per router, so a handler that should not be a tool needs a router of its own: `vehicles.scan_router` (`POST /carriers/{client_id}/vehicles/scan-registration`, cab card → prefilled add-vehicle form) is mounted separately and untagged, because a multipart upload is only reachable from the orchestrator and a sub-agent cannot send one.

### MCP Server (src/mcp/)

A FastMCP server is mounted at `settings.MCP_PATH`. It exposes the FastAPI app's tool-eligible routes as MCP tools via `FastMCP.from_fastapi`. Two auth paths:
- **OAuth 2.1 (Claude Desktop)** — enabled when `MCP_BASE_URL` is set; `GoogleProvider` with JWT signing key = `SECRET_KEY`.
- **Bot API key (`fleetmule-agent-tgbot`)** — `BotApiKeyAuthMiddleware` converts `X-Bot-Api-Key` + `X-Telegram-User-Id` headers into signed synthetic JWTs that `BotTokenVerifier` accepts via FastMCP `MultiAuth`.

Middleware stack (outermost → innermost): `MCPRateLimitMiddleware` → `MCPOriginMiddleware` → `AudBindingMiddleware` → `BotApiKeyAuthMiddleware` → `MCPSessionClientBindingMiddleware` → MCP app. Ordering is load-bearing — see the comment block in `src/main.py:~400`. `aud` is inspected *before* bot_auth replaces the Authorization header with a synthetic JWT. Origin/aud/rate-limit/session-binding all have `off | log_only | enforce` modes gated by settings. RFC 8414/9728 `/.well-known/*` routes are inserted at the root of the parent app.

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
- Session uses `expire_on_commit=False` — objects remain usable after commit

### Endpoints
- Use typed dependencies: `CurrentUser`, `ClientDep`, `DriverDep`, `AsyncSessionDep`
- `CurrentUser` checks `is_active` — use it for all authenticated endpoints
- `CurrentAnyUser` skips active check — avoid unless specifically needed
- Carrier-tier permission gates: `dependencies=[Depends(require_carrier_permission("domain.action"))]`
- System-tier permission gates: `dependencies=[Depends(require_system_permission("system.key"))]`
- Both live in `src/deps/rbac.py`; they read from `fleetmule_core.rbac` services
- Partial updates: `model_dump(exclude_unset=True)` then `setattr` loop
- Nested routes: `/api/v1/carriers/{client_id}/drivers/{driver_id}`
- Tag each route with `agent:<domain>` where applicable so it appears on the MCP surface for the matching tgbot sub-agent. Routes without any `agent:*` tag are excluded automatically — that is the mechanism for keeping a specific handler off the agent tool surface.
- **A body whose fields are all optional must itself be optional** — give the
  parameter a default (`data: ArchiveReason = ArchiveReason()`). FastAPI makes
  a bare Pydantic parameter required even when nothing in it is, and the agent
  surface then cannot call the route at all: its generated tool schema lists no
  required body field, so it sends no body and gets
  `422 {"loc": ["body"], "msg": "Field required"}` — seen in production on
  `archive_vehicle` and `start_inventory_fetch`. Where a bare call genuinely
  should not be allowed, mark the fields that matter `required` instead; do not
  leave the route uncallable.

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

### Logging
- Use `structlog.get_logger()` throughout — JSON in prod, colored console in dev
- User context auto-bound via `structlog.contextvars.bind_contextvars()` in auth dependencies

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
