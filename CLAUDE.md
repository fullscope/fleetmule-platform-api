# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is Fleetmule?

AI-powered safety and compliance platform for trucking/transportation. Manages driver hiring pipelines, DOT compliance monitoring, fleet maintenance, document management, and multi-tenant carrier operations. FastAPI async backend with PostgreSQL/SQLite, SQLModel ORM (Active Record pattern), JWT + Google OAuth auth, and granular RBAC.

Key integrations: Checkr (background checks), FMCSA (compliance), Twilio (SMS), Resend (email), AWS S3 (documents), Pydantic-AI/Gemini (AI agents).

## Commands

```bash
uv sync                                          # Install dependencies
uvicorn src.main:app --reload                    # Dev server (auto-reload)
pytest tests/                                     # All tests
pytest tests/unit/ tests/integration/ tests/e2e/ # By layer
pytest tests/integration/test_clients.py::TestClientsListEndpoint  # Single class
pytest -v --cov=src tests/                       # Verbose + coverage
ruff check src/ && ruff format src/              # Lint + format
alembic revision --autogenerate -m "description" # New migration
alembic upgrade head                             # Apply migrations
```

## Architecture

### Multi-Tenant Design

All resources are scoped to a `carrier_id` (on a still-renamed `client_id` DB column — see RBV2.9 for column rename). `ClientDep` dependency enforces tenant isolation automatically — admins bypass, non-admins must have a `UserClientMembership`. Nested routes follow `/api/v1/clients/{client_id}/...` pattern. The DB table was renamed `clients` → `carriers` in RBV2.8; the Python model `Client` is a deprecated alias for `Carrier`.

Resource-specific dependencies (`DriverDep`, `VehicleDep`, `DocumentDep`, `TaskDep`, etc.) validate that the resource belongs to the client and handle 404s.

### Request Flow

1. Middleware: RequestID → AccessLog → CORS → Session → ProxyHeaders
2. Dependency injection: `AsyncSessionDep` (DB session), `CurrentUser` (JWT → active user), `ClientDep` (tenant validation)
3. Permission check: `require_permission(PERMISSIONS.X)` on route `dependencies=[]`
4. Admin bypass: `ADMIN_ROLES = {"super_admin", "admin"}` skip all permission checks

### App Lifespan (src/main.py)

Startup sequence: `init_db()` (verify connectivity only) → `seed_rbac_v2(db)` (idempotent permissions/roles) → conditional dev data seeding (`DEBUG_SEED_DEV_DUMMY_DATA=true`) → background compliance scan task.

### Settings (src/settings/)

`Settings` inherits from `SecuritySettings`, `InfraSettings`, `ThirdPartySettings`, `AgentSettings`. Loaded from `.env` with prefix `APP_` and nested delimiter `__`. Singleton via `@lru_cache` on `get_settings()`.

### Route Hierarchy (src/api/v1/api.py)

Top-level: `/auth`, `/users`, `/admin`, `/notifications`, `/public`, `/webhooks`, `/research`, `/vehicles/vin-decode`
Client-nested: `/clients/{client_id}/drivers`, `/candidates`, `/documents`, `/esign`, `/vehicles`, `/tasks`, `/compliance`, `/work-orders`
Deep-nested: `/clients/{client_id}/vehicles/{vehicle_id}/pm-schedules`

## Code Conventions

### Models
- Inherit `TimestampMixin, CRUDMixin, SQLModel, table=True`
- Active Record: `.save(db)`, `.find(db, id)`, `.delete(db)`, `.find_all(db)`
- Enums: use `CIEnum` from `src/db/models/enums.py` (case-insensitive). Never redefine it.
- **CRITICAL — Adding new enum values:** `CIEnum` extends `StrEnum`, but SQLAlchemy creates **native PostgreSQL ENUM types** for them. Adding a new value to any `CIEnum` (e.g., `ScheduledTaskType`, `EntityType`, `DriverStatus`) requires an Alembic migration with `ALTER TYPE <enum_name> ADD VALUE IF NOT EXISTS '<new_value>'`. Without this migration, PostgreSQL will reject the new value at runtime with `invalid input value for enum`. Tests pass because SQLite doesn't have native enums — the bug only manifests in production/dev with Postgres.
- PK: `id: int | None = Field(default=None, primary_key=True)`
- Timestamps: always `datetime.now(UTC)`, never `datetime.utcnow()`
- New models must be exported in `src/db/models/__init__.py` for Alembic autogenerate to detect them

### Foreign Keys
- Always use `sa_column=Column(sa.Integer, sa.ForeignKey("table.id", ondelete="CASCADE"), nullable=False, index=True)` pattern
- Do NOT use the string shorthand `foreign_key="table.id"` — it lacks ondelete/index control
- FK columns pointing to `users.id` must be `int` with `sa.Integer` (not `str`/`sa.String`)
- Always include `index=True` on FK columns

### Database
- Table names: plural lowercase (`users`, `clients`, `drivers`)
- Schema changes: Alembic migrations only, never `create_all()` in app code
- All DB operations must be async
- Session uses `expire_on_commit=False` — objects remain usable after commit

### Endpoints
- Use typed dependencies: `CurrentUser`, `ClientDep`, `DriverDep`, `AsyncSessionDep`
- `CurrentUser` checks `is_active` — use it for all authenticated endpoints
- `CurrentAnyUser` skips active check — avoid unless specifically needed
- Permission checks: `dependencies=[Depends(require_permission(PERMISSIONS.X))]`
- Partial updates: `model_dump(exclude_unset=True)` then `setattr` loop
- Nested routes: `/api/v1/clients/{client_id}/drivers/{driver_id}`

### Schemas
- Naming: `{Model}Create`, `{Model}Update`, `{Model}Read` in `src/schemas/`
- Update schemas use `ConfigDict(extra="ignore")` to silently drop unknown fields
- Keep separate from SQLModel table models

### RBAC v2

**System tier:** System roles (`super_admin`, `admin`, `manager`, `user`) are stored denormalized on `users.system_role` (the `user.role` attribute). Only `super_admin` and `admin` bypass all carrier-permission checks — use inline `user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)` checks; do NOT call `user_service.has_admin_role()` (dropped in RBV2.7).

**Carrier tier:** Carrier roles (`carrier_owner`, `carrier_admin`, `recruiter`, `driver_ops`, `fleet_manager`, `viewer`) are rows in `user_carrier_roles` and govern per-carrier access via `require_carrier_permission("key")`.

See [`docs/rbac-v2/policy.md`](../../docs/rbac-v2/policy.md) for the full policy including permission namespaces, migration map, and cache contract.

**How to add a new permission:**
1. Add the permission key to `_CARRIER_PERMISSIONS` or `_SYSTEM_PERMISSIONS` in `fleetmule-core/src/fleetmule_core/rbac/seed.py`.
2. Assign it to the appropriate roles in `_CARRIER_ROLE_PERMISSIONS` or `_SYSTEM_ROLE_PERMISSIONS` in the same file.
3. Gate the endpoint: `dependencies=[Depends(require_carrier_permission("key"))]` or `require_system_permission("system.key")`.
4. Add an integration test asserting 403 for unpermissioned roles and success for the expected roles.
5. Update `docs/rbac-v2/policy.md` if the new key introduces a new namespace.

### Logging
- Use `structlog.get_logger()` throughout — JSON in prod, colored console in dev
- User context auto-bound via `structlog.contextvars.bind_contextvars()` in auth dependencies

### Linting (Ruff)
- Line length: 88, target: py312
- Basic linting enough
- Ignored rules: E501 (line length), B008 (function call default — needed for `Depends()`), C901 (complexity)

## Testing Conventions

- **Fixtures** (`tests/conftest.py`): `db` (auto-rollback), `client` (AsyncClient), `test_user`/`admin_user`/`super_admin_user`, `test_token`/`admin_token`/`super_admin_token`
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

See `issues_today.x.md` for current codebase audit findings (29 open issues across critical/high/medium/low).
