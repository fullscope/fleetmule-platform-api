from datetime import datetime
from typing import Literal

from fleetmule_core.models.user_connection import ConnectionStatus, ConnectorProvider
from sqlmodel import SQLModel


class ConnectionAuthorizeRequest(SQLModel):
    """Optional body for the authorize endpoint.

    ``return_to`` tells the OAuth callback where to send the browser once
    consent is granted — back to Settings (default) or back to the "Meet
    Molly" onboarding wizard.
    """

    return_to: Literal["settings", "onboarding"] = "settings"


class UserConnectionRead(SQLModel):
    """One connected external tool provider, safe for the UI.

    Deliberately excludes every token field — nothing derived from the
    stored refresh token may ever serialize out through this schema.
    """

    provider: ConnectorProvider
    status: ConnectionStatus
    external_account_email: str | None = None
    connected_at: datetime | None = None
    last_used_at: datetime | None = None
    last_error: str | None = None


class ConnectionAuthorizeResponse(SQLModel):
    """Where the browser should send the user to grant consent."""

    authorize_url: str


class ConnectorTokenRead(SQLModel):
    """Short-lived provider access token for the authenticated user."""

    access_token: str
