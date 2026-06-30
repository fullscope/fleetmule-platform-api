# Fleetmule API - Agent Instructions

## About Fleetmule

**Fleetmule** is an AI-powered safety and compliance platform for the trucking and transportation industry. It helps fleet carriers, owner-operators, and logistics companies manage the full lifecycle of driver onboarding, DOT compliance, vehicle maintenance, and regulatory reporting — replacing manual spreadsheets and outdated legacy systems with an intelligent, automated workflow.

**This repository** (`fleetmule-api`) is the backend API powering the Fleetmule platform. Built with FastAPI and SQLModel (async), it handles:

- **Driver hiring pipeline** - Lead tracking, application intake (AI-assisted via Pydantic-AI/Gemini chatbot), background checks (Checkr), MVR/PSP screening, FMCSA Clearinghouse queries, drug testing, orientation, and contract e-signatures
- **Compliance monitoring** - Automated alerts for expiring CDLs, medical certificates, insurance, DOT inspections, UCR/BOC-3 filings, and MCS-150 updates. Continuous FMCSA data sync.
- **Fleet & vehicle management** - Vehicle CRUD, driver-vehicle assignments, preventive maintenance schedules, work orders, DVIR (Driver Vehicle Inspection Reports) with defect tracking
- **Document management** - Upload, storage (AWS S3), PDF generation (applications, e-sign packets), and OCR processing
- **Multi-tenant client system** - Each carrier is a "client" with isolated data, user memberships, and role-based access control
- **Notifications** - Email (Resend), SMS (Twilio), Telegram bot integrations for hiring pipeline events

Tech stack: Python 3.10+, FastAPI, SQLModel, PostgreSQL/SQLite, Alembic, JWT + Google OAuth, RBAC permissions.

## Critical Rules

- FK columns to `users.id` must be `int` with `sa.Integer` (not `str`/`sa.String`)
- Timestamps: `datetime.now(UTC)` only, never `datetime.utcnow()`
- FKs: use `sa_column=Column(sa.Integer, sa.ForeignKey(..., ondelete="CASCADE"), nullable=False, index=True)` - not string shorthand
- Enums: import `CIEnum` from `src/db/models/enums.py` - never redefine it
- Models must inherit `TimestampMixin, CRUDMixin, SQLModel, table=True`
- Endpoints must use `CurrentUser` (checks `is_active`) for auth - not `CurrentAnyUser`
- FK columns must include `index=True` and appropriate `ondelete` behavior
- All DB operations and HTTP calls must be async
- Schema changes require Alembic migrations - never use `create_all()`

## File Locations

| What | Where |
|------|-------|
| Models | `src/db/models/{domain}.py` |
| Model base classes | `src/db/models/base.py` (CRUDMixin, TimestampMixin) |
| Enums | `src/db/models/enums.py` (CIEnum) |
| Endpoints | `src/api/v1/endpoints/{domain}.py` |
| Router registry | `src/api/v1/api.py` |
| Dependencies | `src/api/deps.py` (CurrentUser, ClientDep, AsyncSessionDep) |
| Schemas | `src/schemas/{domain}.py` ({Model}Create, {Model}Update, {Model}Read) |
| Services | `src/services/{domain}_service.py` |
| Security/Auth | `src/core/security.py` (JWT, password hashing, ADMIN_ROLES) |
| RBAC definitions | `fleetmule_core.auth.permissions` (PERMISSIONS class); v2 models in `fleetmule_core.models.system_role`, `fleetmule_core.models.carrier_role`, etc. |
| Settings | `src/settings/settings.py`, `security.py`, `infra.py` |
| Tests | `tests/{unit\|integration\|e2e}/test_{domain}.py` |
| Test fixtures | `tests/conftest.py` |

## Model Pattern

```python
from datetime import UTC, datetime
from typing import Optional
import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel
from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum

class MyStatus(CIEnum):
    active = "active"
    inactive = "inactive"

class MyModel(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "my_models"

    id: int | None = Field(default=None, primary_key=True)
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    name: str = Field(nullable=False, max_length=255)
    status: MyStatus = Field(default=MyStatus.active)
    created_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
```

## Endpoint Pattern

```python
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from fleetmule_core.auth.permissions import PERMISSIONS
from fastapi import APIRouter, Depends
from src.api.deps import require_permission

router = APIRouter()

@router.get("/")
async def list_items(
    client: ClientDep,
    db: AsyncSessionDep,
    current_user: CurrentUser,
):
    # ClientDep auto-validates client access
    ...

@router.post("/", dependencies=[Depends(require_permission(PERMISSIONS.TASKS_CREATE))])
async def create_item(
    client: ClientDep,
    item_in: ItemCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
):
    ...
```

## Testing

```bash
pytest tests/              # All tests
pytest tests/unit/         # Unit only
pytest tests/integration/  # Integration only
```

Key fixtures from `tests/conftest.py`:
- `db` - async session with auto-rollback (function-scoped)
- `client` - AsyncClient for HTTP testing
- `test_user` / `admin_user` / `super_admin_user` - pre-created users
- `test_token` / `admin_token` / `super_admin_token` - JWT tokens

## Git Commits

Format: `emoji type(scope): description`

Examples: `✨ feat(db):`, `🐛 fix(models):`, `💡 refactor(tasks):`, `🧪 test(auth):`
