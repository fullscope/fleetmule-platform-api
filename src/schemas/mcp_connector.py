from datetime import datetime

from fleetmule_core.models.user_mcp_connector import McpAuthType
from pydantic import ConfigDict
from sqlmodel import Field, SQLModel


class McpConnectorCreate(SQLModel):
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(default="", max_length=500)
    url: str = Field(min_length=1, max_length=2000)
    auth_type: McpAuthType = McpAuthType.none
    auth_header_name: str | None = Field(default=None, max_length=100)
    auth_secret: str | None = Field(default=None, max_length=2000)
    allowed_tools: list[str] | None = Field(default=None, max_length=60)
    enabled: bool = True


class McpConnectorUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, min_length=1, max_length=60)
    description: str | None = Field(default=None, max_length=500)
    url: str | None = Field(default=None, min_length=1, max_length=2000)
    auth_type: McpAuthType | None = None
    auth_header_name: str | None = Field(default=None, max_length=100)
    # Absent or empty = keep the stored secret; non-empty = replace it.
    auth_secret: str | None = Field(default=None, max_length=2000)
    allowed_tools: list[str] | None = Field(default=None, max_length=60)
    enabled: bool | None = None


class McpConnectorRead(SQLModel):
    """One custom MCP connector, safe for the UI.

    Deliberately excludes the secret field — nothing derived from the stored
    secret may ever serialize out through this schema. ``has_auth_secret``
    lets the UI show "secret on file" without holding the value.
    """

    id: int
    name: str
    description: str
    url: str
    auth_type: McpAuthType
    auth_header_name: str | None = None
    has_auth_secret: bool
    allowed_tools: list[str] | None = None
    enabled: bool
    created_at: datetime | None = None
    updated_at: datetime | None = None


class McpConnectorTestResult(SQLModel):
    """Outcome of a live handshake with the connector's MCP server."""

    ok: bool
    tool_count: int | None = None
    tools: list[str] = []
    error: str | None = None


class McpConnectorAuthHeaders(SQLModel):
    """Composed wire headers for one connector (Tier-2 bot consumption)."""

    headers: dict[str, str]
