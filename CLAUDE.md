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

All resources are scoped to a `client_id` (carrier/company). `ClientDep` dependency enforces tenant isolation automatically — `super_admin` and `admin` system roles bypass all checks; carrier-role users must pass a carrier-tier permission check via `require_carrier_permission`. Nested routes follow `/api/v1/clients/{client_id}/...` pattern.

Resource-specific dependencies (`DriverDep`, `VehicleDep`, `DocumentDep`, `TaskDep`, etc.) validate that the resource belongs to the client and handle 404s.

### Request Flow

1. Middleware: RequestID → AccessLog → CORS → Session → ProxyHeaders
2. Dependency injection: `AsyncSessionDep` (DB session), `CurrentUser` (JWT → active user), `ClientDep` (tenant validation)
3. Permission check: `require_carrier_permission("key")` or `require_system_permission("system.key")` on route `dependencies=[]`
4. Admin bypass: `super_admin` and `admin` system roles bypass all carrier-permission checks (read from denormalized `users.system_role`)

### App Lifespan (src/main.py)

Startup sequence: `init_db()` (verify connectivity only) → `seed_rbac_v2(db)` (idempotent permissions/roles) → conditional dev data seeding (`DEBUG_SEED_DEV_DUMMY_DATA=true`) → background compliance scan task.

### Settings (src/settings/)

`Settings` inherits from `SecuritySettings`, `InfraSettings`, `ThirdPartySettings`, `AgentSettings`. Loaded from `.env` with prefix `APP_` and nested delimiter `__`. Singleton via `@lru_cache` on `get_settings()`.

### Route Hierarchy (src/api/v1/api.py)

Top-level: `/auth`, `/users`, `/admin`, `/notifications`, `/public`, `/webhooks`, `/research`, `/vehicles/vin-decode`
Client-nested: `/clients/{client_id}/drivers`, `/candidates`, `/documents`, `/esign`, `/vehicles`, `/tasks`, `/compliance`, `/work-orders`
Deep-nested: `/clients/{client_id}/vehicles/{vehicle_id}/pm-schedules`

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
- Nested routes: `/api/v1/clients/{client_id}/drivers/{driver_id}`

### Schemas
- Naming: `{Model}Create`, `{Model}Update`, `{Model}Read` in `src/schemas/`
- Update schemas use `ConfigDict(extra="ignore")` to silently drop unknown fields
- Keep separate from SQLModel table models

### RBAC v2

**System tier:** System roles (`super_admin`, `admin`, `manager`, `user`) are stored denormalized on `users.system_role` (the `user.role` attribute). Only `super_admin` and `admin` bypass all carrier-permission checks. Use inline `user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)` checks — do NOT add new shim helpers like the dropped `has_admin_role`.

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
