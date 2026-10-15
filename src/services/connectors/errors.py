"""Typed errors of the connector engine.

``code`` is the stable machine-readable string surfaced to the web client in
``?connect_error=`` redirects and in ``{"detail": {"code": ...}}`` bodies.
"""

from __future__ import annotations


class ConnectorError(Exception):
    """Base class. ``code`` is safe to show/forward; the message is for logs."""

    code = "connector_error"

    def __init__(self, message: str = "", *, code: str | None = None) -> None:
        super().__init__(message or (code or self.code))
        if code is not None:
            self.code = code


class DiscoveryError(ConnectorError):
    """The MCP server's OAuth metadata could not be discovered or was unsafe."""

    code = "discovery_failed"


class RegistrationError(ConnectorError):
    """Dynamic client registration is unsupported or was rejected."""

    code = "registration_failed"


class OAuthExchangeError(ConnectorError):
    """The token endpoint rejected a code exchange."""

    code = "exchange_failed"


class NotConnected(ConnectorError):
    """The user has no usable connection for this connector."""

    code = "not_connected"


class ReconnectRequired(ConnectorError):
    """The stored grant is dead (``invalid_grant``); the user must reconnect."""

    code = "reconnect_required"


class ConnectorUnavailable(ConnectorError):
    """Required server-side configuration (client creds / platform key) is missing."""

    code = "not_configured"
