# FleetMule API

FastAPI-based fleet management platform API. Async-first, PostgreSQL/SQLite, SQLModel ORM with Active Record pattern, JWT + Google OAuth auth, granular RBAC permission system.

Key integrations: Checkr (background checks), FMCSA (compliance), Twilio (SMS), Resend (email), AWS S3 (documents), Pydantic-AI/Gemini (AI agents).

## Tech Stack

- **Runtime**: Python 3.10+, FastAPI, Uvicorn
- **ORM**: SQLModel (Pydantic + SQLAlchemy), async via AsyncSession
- **Database**: PostgreSQL (asyncpg) or SQLite (aiosqlite)
- **Migrations**: Alembic
- **Auth**: PyJWT (HS256), Authlib (Google OAuth), pwdlib/Argon2
- **Testing**: pytest, pytest-asyncio (auto mode), pytest-cov
- **Linting**: Ruff (line-length=88, target py312)
- **Logging**: structlog (JSON in prod, colored console in dev)

## Commands

```bash
uv sync                                          # Install dependencies
uvicorn src.main:app --reload                    # Dev server (auto-reload)
pytest tests/                                     # All tests
pytest tests/unit/ tests/integration/ tests/e2e/ # By layer
pytest -v --cov=src tests/                       # Verbose + coverage
ruff check src/ && ruff format src/              # Lint + format
alembic revision --autogenerate -m "description" # New migration
alembic upgrade head                             # Apply migrations
```

## Code Conventions

### Models
- Inherit `TimestampMixin, CRUDMixin, SQLModel, table=True`
- Active Record: `.save(db)`, `.find(db, id)`, `.delete(db)`, `.find_all(db)`
- Enums: use `CIEnum` from `src/db/models/enums.py` (case-insensitive). Never redefine it.
- PK: `id: int | None = Field(default=None, primary_key=True)`
- Timestamps: always `datetime.now(UTC)`, never `datetime.utcnow()`

### Foreign Keys
- Always use `sa_column=Column(sa.Integer, sa.ForeignKey("table.id", ondelete="CASCADE"), nullable=False, index=True)` pattern
- Do NOT use the string shorthand `foreign_key="table.id"` - it lacks ondelete/index control
- FK columns pointing to `users.id` must be `int` with `sa.Integer` (not `str`/`sa.String`)
- Always include `index=True` on FK columns

### Database
- Table names: plural lowercase (`users`, `clients`, `drivers`)
- Schema changes: Alembic migrations only, never `create_all()` in app code
- All DB operations must be async

### Endpoints
- Use typed dependencies: `CurrentUser`, `ClientDep`, `DriverDep`, `AsyncSessionDep`
- `CurrentUser` checks `is_active` - use it for all authenticated endpoints
- `CurrentAnyUser` skips active check - avoid unless specifically needed
- Admin bypass: `ADMIN_ROLES = {"super_admin", "admin"}` in `src/core/security.py`
- Permission checks: `dependencies=[Depends(require_permission(PERMISSIONS.X))]`
- Nested routes: `/api/v1/clients/{client_id}/drivers/{driver_id}`

### Schemas
- Naming: `{Model}Create`, `{Model}Update`, `{Model}Read` in `src/schemas/`
- Keep separate from SQLModel table models

### RBAC
- Permission keys: `"domain.action"` (e.g., `"clients.view"`, `"drivers.create"`)
- Defined in `src/db/models/rbac.py::PERMISSIONS` class
- Seeded on startup via `seed_rbac(db)` - idempotent
- Admin/super_admin bypass all permission checks

## Testing Conventions

- **Fixtures** (`tests/conftest.py`): `db` (auto-rollback), `client` (AsyncClient), `test_user`/`admin_user`/`super_admin_user`, `test_token`/`admin_token`/`super_admin_token`
- **Organization**: class-based by endpoint (`TestClientsListEndpoint`)
- **Naming**: `test_<action>_<condition>_<expected_result>`
- **Async**: all tests are async (asyncio_mode = "auto")
- **Isolation**: function-scoped DB session with transaction rollback

## Project Structure

```
src/
  api/v1/endpoints/   # 16 endpoint modules (auth, clients, drivers, vehicles, ...)
  api/deps.py         # Typed dependencies (CurrentUser, ClientDep, AsyncSessionDep, ...)
  api/v1/api.py       # Router registry
  core/security.py    # JWT, password hashing, ADMIN_ROLES
  db/models/          # SQLModel table models (14 files)
  db/models/base.py   # CRUDMixin, TimestampMixin
  db/models/enums.py  # CIEnum base class
  db/session.py       # AsyncSessionPool, engine creation
  db/encryption.py    # Field-level encryption (SSN)
  schemas/            # Pydantic request/response schemas (17 files)
  services/           # Business logic (13 modules)
  services/agents/    # Pydantic-AI agents (Gemini)
  settings/           # Settings, SecuritySettings, InfraSettings
  main.py             # FastAPI app, middleware, lifespan
tests/
  conftest.py         # All shared fixtures
  unit/               # Model, service, utility tests
  integration/        # API endpoint tests
  e2e/                # Complete workflow tests
alembic/              # Database migrations
```

## Git Conventions

Commit format: `emoji type(scope): description`

- `✨ feat(scope):` - new feature
- `🐛 fix(scope):` - bug fix
- `💡 refactor(scope):` - refactoring
- `🧪 test(scope):` - tests
- `📝 docs(scope):` - documentation

## Known Issues

See `issues_today.md` for current codebase audit findings.
