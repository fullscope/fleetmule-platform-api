# Molly connectors directory

Connectors let Molly read from a user's own tools (Google Workspace, Notion,
Stripe, ...) and from platform services. Everything is **read-only**: scopes
are requested read-only where the vendor allows it, and tools are filtered by
`fleetmule_core.connectors.policy.is_read_only_tool` on the agents side.

The catalog (what exists, auth kind, MCP URL) lives in
`fleetmule-core/src/fleetmule_core/connectors/`. This repo holds the engine
in `src/services/connectors/` and the HTTP surface in
`src/api/v1/endpoints/connectors.py`.

## Auth kinds

| Kind | Connect step | Credentials sent to the MCP server |
|---|---|---|
| `google` | Existing Google flow (legacy routes, per-product callback) | `Authorization: Bearer` from `connector_token_service` |
| `mcp_oauth` | Generic OAuth below | cached/refreshed access token |
| `oauth_preregistered` | Same engine, vendor app registered by hand | cached/refreshed access token |
| `api_key` | User pastes a key; validated by a live `list_tools` | `{header_name: value_prefix + key}` |
| `platform_key` | None (built in) | our own key from env |
| `carrier_integration` | Managed in Carrier Integrations | none (tools come from the agent tool manifest) |

## Generic OAuth flow (`mcp_oauth`)

1. `POST /api/v1/users/me/connectors/{slug}/authorize`
2. Discovery (`discovery.py`): unauthenticated probe of the MCP URL, parse
   `WWW-Authenticate: Bearer resource_metadata=...` (RFC 9728), else
   `/.well-known/oauth-protected-resource[/path]`; then the authorization
   server's `/.well-known/oauth-authorization-server` (RFC 8414) with OIDC
   fallback. Every URL passes the core SSRF guard (`validate_connector_url`),
   https only in prod/staging, 10 s timeouts, manual validated redirects.
3. Dynamic client registration (RFC 7591), once per connector, stored in
   `mcp_oauth_clients`. Re-registered if the redirect URI changes or the
   server answers `invalid_client`.
4. Authorize URL with PKCE S256 and `resource` (RFC 8707). Scopes: the catalog
   entry's `scopes`, else the scope named in the server's 401 challenge, else
   none (server default). We deliberately never request the server's whole
   `scopes_supported`, which would include write/admin scopes.
5. State is a signed JWT (10 min) carrying user, slug, return target, nonce
   and the **Fernet-encrypted PKCE verifier**: stateless and multi-worker safe.
6. `GET /api/v1/connectors/{slug}/callback` exchanges the code, stores tokens
   (encrypted) and 302s to `{FRONTEND}/settings/connectors?connected={slug}` or
   `?connect_error={code}&connector={slug}` (`onboarding` -> `/welcome`,
   `chat` -> `/chat`).

Error codes in `connect_error`: `consent_denied`, `provider_error`,
`expired_state`, `invalid_callback`, `issuer_mismatch`, `exchange_failed`,
`registration_stale`, `server_error`.

## Token lifecycle

`credentials.headers_for(db, user, slug)` is the single entry point. Access
tokens are cached in Redis (Fernet-encrypted, TTL = expiry - 60 s) with an
in-process fallback when Redis is unavailable. A token expiring within 60 s is
refreshed; rotated refresh tokens are stored. `invalid_grant` marks the
connection `error` and raises `ReconnectRequired` (HTTP 409
`reconnect_required` on the credentials endpoint). The Telegram bot and other
REST consumers read `GET /api/v1/users/me/connectors/{slug}/credentials`
(same auth as `GET /users/me/connections/{slug}/token`); Molly web chat uses
the in-process provider in `services/chat/web_surface.py`.

## Registering the redirect URI

Every non-Google connector uses one redirect URI per slug:

```
{APP_API_BASE_URL}/api/v1/connectors/{slug}/callback
```

Dynamic-registration connectors register it themselves. Google keeps its
per-product `/api/v1/connections/{google-slug}/callback` URIs.

## Wave B: preregistered vendor apps

These stay "not configured" / "coming soon" until the env vars are set. Create
an OAuth app at the vendor, register the redirect URI above, request only
read scopes, then set:

| Connector | Redirect URI slug | Env |
|---|---|---|
| Slack | `slack` | `APP_SLACK_OAUTH_CLIENT_ID`, `APP_SLACK_OAUTH_CLIENT_SECRET` |
| Atlassian (Jira + Confluence) | `atlassian` | `APP_ATLASSIAN_OAUTH_CLIENT_ID`, `APP_ATLASSIAN_OAUTH_CLIENT_SECRET` |
| Box | `box` | `APP_BOX_OAUTH_CLIENT_ID`, `APP_BOX_OAUTH_CLIENT_SECRET` |
| ClickUp | `clickup` | `APP_CLICKUP_OAUTH_CLIENT_ID`, `APP_CLICKUP_OAUTH_CLIENT_SECRET` |
| Close CRM | `close` | `APP_CLOSE_OAUTH_CLIENT_ID`, `APP_CLOSE_OAUTH_CLIENT_SECRET` |

Platform key: `APP_GOOGLE_MAPS_MCP_API_KEY` (Google Maps Platform key with the
Maps Grounding Lite API enabled). Empty = the Google Maps connector reads
"not configured".

A new vendor needs only a catalog entry in core; its env names must exist as
`Settings` fields (or real process env) for `env_value` to see them.

## Operational notes

- None of these routes carry `agent:*` tags; Molly cannot manage connections.
- The SSRF guard resolves DNS before the request, so DNS rebinding between
  check and fetch is not fully closed (same limitation as custom MCP connectors).
- The legacy Google callback still redirects to `/settings?connected=...`.
