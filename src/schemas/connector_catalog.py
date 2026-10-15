"""Schemas for the Molly connectors directory (``/connectors/catalog`` & co).

Mirrors the TypeScript contract in docs/tickets/molly-connectors/PLAN.md.
Nothing here carries a token or key.
"""

from datetime import datetime
from typing import Literal

from pydantic import Field, field_validator
from sqlmodel import SQLModel

AuthKindLiteral = Literal[
    "google",
    "mcp_oauth",
    "oauth_preregistered",
    "api_key",
    "platform_key",
    "carrier_integration",
]
AvailabilityLiteral = Literal["available", "not_configured", "coming_soon"]
ConnectionStatusLiteral = Literal[
    "not_connected", "active", "error", "built_in", "carrier_managed"
]


class ConnectorCategoryRead(SQLModel):
    key: str
    label: str


class ConnectorConnectionRead(SQLModel):
    status: ConnectionStatusLiteral = "not_connected"
    external_account_email: str | None = None
    connected_at: datetime | None = None
    last_used_at: datetime | None = None
    last_error: str | None = None


class CarrierIntegrationStatusRead(SQLModel):
    provider: str
    status: Literal["connected", "not_connected", "error"]


class ConnectorCard(SQLModel):
    slug: str
    name: str
    description: str
    molly_hint: str = ""
    category: str
    logo: str
    vendor_domain: str
    auth_kind: AuthKindLiteral
    availability: AvailabilityLiteral
    docs_url: str | None = None
    api_key_label: str | None = None
    api_key_help_url: str | None = None
    connection: ConnectorConnectionRead
    carrier_integration: CarrierIntegrationStatusRead | None = None


class ConnectorCatalogRead(SQLModel):
    categories: list[ConnectorCategoryRead]
    connectors: list[ConnectorCard]


class ConnectorAuthorizeRequest(SQLModel):
    return_to: Literal["settings", "onboarding", "chat"] = "settings"


class ConnectorAuthorizeResponse(SQLModel):
    authorize_url: str


class ConnectorApiKeyRequest(SQLModel):
    api_key: str = Field(min_length=1, max_length=4096)

    @field_validator("api_key")
    @classmethod
    def _clean(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("api_key must not be blank")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
            raise ValueError("api_key must not contain control characters")
        return value


class ConnectorCompleteRequest(SQLModel):
    """What the web app forwards from the OAuth callback redirect."""

    code: str = Field(min_length=1, max_length=4096)
    state: str = Field(min_length=1, max_length=8192)
    iss: str | None = Field(default=None, max_length=2048)


class ConnectorCompleteResponse(SQLModel):
    card: ConnectorCard
    return_to: Literal["settings", "onboarding", "chat"]


class ConnectorCredentialsRead(SQLModel):
    slug: str
    mcp_url: str | None
    transport: str
    headers: dict[str, str]
