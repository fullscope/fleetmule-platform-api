"""Carrier-scoped screening-vendor account schemas (StarPoint, ticket 4).

Mirrors ``fleetmule_core.services.screening_account_service.public_view()``
exactly on the read side — no ``password`` / ``password_encrypted`` field
anywhere in this module. See ``src/api/v1/endpoints/screening_accounts.py``
for why the write schema (``ScreeningAccountUpsert``) is what keeps the whole
router off the agent tool surface.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel


class ScreeningAccountRead(SQLModel):
    """Precisely the keys ``screening_account_service.public_view()`` returns.

    No ``password``, no ``password_encrypted`` — ``has_password`` is a
    presence indicator only.
    """

    id: int
    client_id: int
    provider: str
    account_number: str
    username: str
    status: str
    last_login_at: datetime | None = None
    verified_at: datetime | None = None
    last_error: str | None = None
    has_password: bool
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ScreeningAccountUpsert(SQLModel):
    """The body of ``PUT .../screening-accounts/{provider}``.

    ``password=None`` (the default — i.e. the field omitted entirely) keeps
    the stored secret; the core service already implements that. A blank
    string is refused here with a 422 rather than reaching the service, which
    would otherwise store nothing for a value that looked like an edit.
    """

    model_config = ConfigDict(extra="ignore")

    account_number: str = Field(min_length=1)
    username: str = Field(min_length=1)
    password: str | None = None

    @field_validator("account_number", "username")
    @classmethod
    def _strip_and_reject_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("must not be blank or whitespace-only")
        return stripped

    @field_validator("password")
    @classmethod
    def _reject_blank_password(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError(
                "password must not be blank — omit the field to keep the "
                "stored password, or provide a non-empty value to change it"
            )
        return v


class ScreeningAccountStatusRead(SQLModel):
    """Agent-safe status card — no secret-shaped name, ever.

    Mirrors ``AccuSourceCredentialsStatusResponse``: presence/status booleans
    and strings only, which is exactly why this is the one route in the
    router that may carry ``agent:compliance``.
    """

    configured: bool
    status: str | None = None
    last_login_at: datetime | None = None
    verified_at: datetime | None = None
    suggested_action: str | None = None


class ScreeningAccountTestLoginRead(SQLModel):
    """Result of a live test-login — never the portal's raw HTML or an
    exception string, only a user-facing summary."""

    success: bool
    message: str
    category: str | None = None
