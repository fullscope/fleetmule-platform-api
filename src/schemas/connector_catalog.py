"""Schemas for the Molly connectors directory (``/connectors/catalog`` & co).

Mirrors the TypeScript contract in docs/tickets/molly-connectors/PLAN.md.
Nothing here carries a token or key.
"""

from datetime import datetime
from typing import Literal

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
    read_only: Literal[True] = True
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
    api_key: str


class ConnectorCredentialsRead(SQLModel):
    slug: str
    mcp_url: str | None
    transport: str
    headers: dict[str, str]
