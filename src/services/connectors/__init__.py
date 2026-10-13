"""Generic connector engine for the Molly connectors directory.

The catalog itself (what connectors exist, their auth kind, MCP url, read-only
policy) lives in ``fleetmule_core.connectors``. This package is the API-side
machinery that turns a catalog entry into working credentials:

- ``discovery``     RFC 9728 / RFC 8414 / OIDC metadata discovery for MCP servers.
- ``registration``  RFC 7591 dynamic client registration, once per connector.
- ``oauth_flow``    authorize URL (PKCE + RFC 8707), code exchange, refresh, revoke.
- ``credentials``   ``headers_for`` — wire headers for any auth kind.
- ``token_cache``   Redis access-token cache with an in-process fallback.
- ``probe``         live MCP ``list_tools`` used to validate pasted API keys.

Google connectors keep using ``src.services.connector_token_service``.
"""
