# Molly connectors directory

Connectors let Molly work with a user's own tools (Google Workspace, Notion,
Stripe, ...) and from platform services. Molly gets all tools of a connected
connector.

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
   `mcp_oauth_clients`. Re-registered (upsert, never deleted) if the redirect
   URI changes or the client secret expires. Each connection keeps its own
   client id (and Fernet-encrypted secret) in `credential_metadata`, so a
   re-registration never strands existing users: refresh and revoke use the
   connection's own client. `registration_access_token` is never stored.
4. Authorize URL with PKCE S256 and `resource` (RFC 8707). Scopes: the catalog
   entry's `scopes`; with none, no `scope` parameter is sent and the server's
   default grant applies. `offline_access` is added only when explicit scopes
   are sent and the server lists it. A server that issues no refresh token
   without `offline_access` therefore yields a connection that must be
   reconnected when its access token expires (logged as
   `connector_connected_without_refresh_token`).
5. State is a signed JWT (10 min, `aud=fm-connector-state`) carrying user, slug,
   return target, nonce, the registration `client_id` and the
   **Fernet-encrypted PKCE verifier**: stateless and multi-worker safe.
6. `GET /api/v1/connectors/{slug}/callback` (unauthenticated) exchanges
   nothing. It validates the state signature, expiry and slug, then 302s to
   `{FRONTEND}/settings/connectors/complete?slug=&code=&state=[&iss=]`. On
   denial or error it 302s to `{FRONTEND}{target}?connect_error={code}&connector={slug}`
   (`target`: `settings` -> `/settings/connectors`, `onboarding` -> `/welcome`,
   `chat` -> `/chat`, from the state when it is readable).
7. The web app posts `{code, state, iss?}` to
   `POST /api/v1/users/me/connectors/{slug}/complete` as the signed-in user.
   The server checks `state.user_id == current user` (403
   `state_user_mismatch`), the slug, expiry, claims the state nonce once
   (Redis `SET NX EX`; replay is 409 `state_already_used`), checks the issuer
   (RFC 9207 `iss`, required when the server advertises it), exchanges the code
   and stores the connection. Response: `{card, return_to}`. This split is what
   stops account-linking CSRF: the browser that finishes consent must be the
   signed-in user who started the flow. Failures return
   `{"detail": {"code", "message"}}` with the same codes as below.

Token, revocation and registration calls never follow redirects. Discovery
GETs follow same-origin redirects only, each hop SSRF-validated.

Error codes in `connect_error`: `consent_denied`, `provider_error`,
`expired_state`, `invalid_callback`, `issuer_mismatch`, `exchange_failed`,
`registration_stale`, `server_error`.

## Token lifecycle

`credentials.headers_for(db, user, slug)` is the single entry point. Access
tokens are cached in Redis (Fernet-encrypted, TTL = expiry - 60 s) with an
in-process fallback when Redis is unavailable (TTL capped at 10 minutes).
A token expiring within 60 s is refreshed under a per-(user, connector) Redis
lock, re-reading the stored refresh token afterwards, and a connection is
marked dead only when the refresh token that failed is still the stored one.
Rotated refresh tokens are stored. `invalid_grant` marks the
connection `error` and raises `ReconnectRequired` (HTTP 409
`reconnect_required` on the credentials endpoint). The Telegram bot and other
REST consumers read `GET /api/v1/users/me/connectors/{slug}/credentials`
(same auth as `GET /users/me/connections/{slug}/token`); Molly web chat uses
the in-process provider in `services/chat/web_surface.py`. The credentials route is bot-only: it requires the shared
`X-Bot-Api-Key` on top of the resolved user (like `mcp-connectors/{id}/auth-headers`),
is hidden from the OpenAPI schema, and answers a browser session with 403 for
every auth kind, since it returns raw tokens, pasted keys and our platform key.

## Registering the redirect URI

Every non-Google connector uses one redirect URI per slug:

```
{APP_API_BASE_URL}/api/v1/connectors/{slug}/callback
```

Dynamic-registration connectors register it themselves. Google keeps its
per-product `/api/v1/connections/{google-slug}/callback` URIs.

## Wave B: preregistered vendor apps

These stay "not configured" / "coming soon" until the env vars are set. Create
an OAuth app at the vendor, register the redirect URI above, then set:

| Connector | Redirect URI slug | Env |
|---|---|---|
| Slack | `slack` | `APP_SLACK_OAUTH_CLIENT_ID`, `APP_SLACK_OAUTH_CLIENT_SECRET` |
| Box | `box` | `APP_BOX_OAUTH_CLIENT_ID`, `APP_BOX_OAUTH_CLIENT_SECRET` |

Platform key: `APP_GOOGLE_MAPS_MCP_API_KEY` (Google Maps Platform key with the
Maps Grounding Lite API enabled). Empty = the Google Maps connector reads
"not configured".

A new vendor needs only a catalog entry in core; its env names must exist as
`Settings` fields (or real process env) for `env_value` to see them.

## Operational notes

- None of these routes carry `agent:*` tags; Molly cannot manage connections.
- The SSRF guard resolves DNS before the request, so DNS rebinding between
  check and fetch is not fully closed (same limitation as custom MCP connectors).
- The legacy Google callback redirects to `/settings/connectors?connected=...`.

## Known follow-ups

- **Legacy Google flow has the same account-linking weakness** as the generic
  flow had before the `/complete` split: `connector_token_service.create_state_token`
  and `/connections/{slug}/callback` bind the state to a user id, not to the
  browser that completes consent (mitigated a little by `prompt=consent`). It
  is unchanged here because the Google redirect URIs are registered in the
  Google console; moving it to the same callback -> `/complete` shape is a
  follow-up.
- DNS rebinding between the SSRF check and the request is not closed (needs a
  pinning transport); catalog URLs are fixed vendor hosts.
- The credentials endpoint serves long-lived API keys and OAuth access tokens to
  anyone holding `BOT_API_KEY` for any user id (as the Google token route
  already did). Each serve is logged (`connector_credentials_served`) without
  the headers; restricting it to the `tgbot` surface is a follow-up.
