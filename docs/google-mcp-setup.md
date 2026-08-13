# Google Workspace connector setup

How to make **Settings → Integrations → Google Workspace** work in an
environment. Users connect their own Google account per product; Molly then
reads from it (read-only) in web chat and Telegram DMs.

Everything here is Google Cloud console configuration plus two env vars.
There is no per-environment code change.

**Budget ~20 minutes**, plus Google verification lead time if you are rolling
out to external users (see [Consent screen mode](#3-consent-screen-mode)).

---

## Prerequisites

- A Google Cloud project. Fleetmule reuses the project that already owns the
  Google **sign-in** OAuth client — you do not need a second client.
- Console access to that project: **APIs & Services** and **Google Auth
  Platform**.
- The API deployed with a reachable `APP_API_BASE_URL` (Google redirects a
  browser there, so `localhost` works for local dev but the URL must be exact).

---

## 1. Enable the MCP APIs

**This is the step people miss.** Each Workspace product exposes its MCP
surface as its *own* enableable API, separate from the classic product API.
Enabling "Google Calendar API" does **not** enable "Calendar MCP API".

Enable one per product you intend to offer:

| Product | API to enable | Service name |
|---|---|---|
| Calendar | Calendar MCP API | `calendarmcp.googleapis.com` |
| Gmail | Gmail MCP API | `gmailmcp.googleapis.com` |
| Drive | Drive MCP API | `drivemcp.googleapis.com` |
| Docs | Docs MCP API | `docsmcp.googleapis.com` |
| Sheets | Sheets MCP API | `sheetsmcp.googleapis.com` |
| Slides | Slides MCP API | `slidesmcp.googleapis.com` |
| Chat | Chat MCP API | `chatmcp.googleapis.com` |
| Contacts | People API | `people.googleapis.com` |

Enable each at:

```
https://console.developers.google.com/apis/api/<service-name>/overview?project=<PROJECT_ID>
```

Allow a few minutes to propagate.

> **Why this bites:** without it, OAuth consent still succeeds, the connection
> is stored, tokens refresh fine, and the UI shows a healthy green connection —
> but every query fails. Nothing in the product points at the API being off.

---

## 2. Redirect URIs

Google matches redirect URIs **exactly**, and each product has its own callback
so the exchange knows which product's tokens it just received.

Under **APIs & Services → Credentials → your OAuth 2.0 Client ID → Authorized
redirect URIs**, add one line per product, replacing `{API_BASE_URL}` with the
environment's `APP_API_BASE_URL`:

```
{API_BASE_URL}/api/v1/connections/google-calendar/callback
{API_BASE_URL}/api/v1/connections/google-gmail/callback
{API_BASE_URL}/api/v1/connections/google-drive/callback
{API_BASE_URL}/api/v1/connections/google-docs/callback
{API_BASE_URL}/api/v1/connections/google-sheets/callback
{API_BASE_URL}/api/v1/connections/google-slides/callback
{API_BASE_URL}/api/v1/connections/google-chat/callback
{API_BASE_URL}/api/v1/connections/google-people/callback
```

Local development uses `http://localhost:8000` as the base.

---

## 3. Consent screen mode

Under **Google Auth Platform → Audience**. This choice decides how much
verification work you take on and how often users must reconnect.

| Mode | Who can connect | Verification | Refresh tokens |
|---|---|---|---|
| **Internal** | Only your Workspace org | None | Do not expire |
| **External + Testing** | Listed test users (max 100) | None | **Expire after 7 days** |
| **External + Published** | Anyone | Required; restricted scopes also need annual CASA | Do not expire |

**Recommendation: use Internal** when every user belongs to your Google
Workspace organization. It is the only mode that avoids both the verification
process and the 7-day reconnect treadmill.

Testing mode is fine for a quick trial, but expect connections to flip to
"reconnect needed" about weekly — that is Google expiring the refresh token,
not a bug.

---

## 4. Declare scopes (Data Access)

Under **Google Auth Platform → Data Access**. This drives the consent screen
and is what Google verifies against when you publish.

Declare exactly these 15 — the full set the code requests across all eight
products. Declaring **more** than this increases verification burden for no
benefit, since the code never requests them and the agent's tool allowlist
blocks write tools regardless.

```
https://www.googleapis.com/auth/calendar.calendarlist.readonly
https://www.googleapis.com/auth/calendar.events.readonly
https://www.googleapis.com/auth/calendar.events.freebusy
https://www.googleapis.com/auth/gmail.readonly                   # RESTRICTED
https://www.googleapis.com/auth/drive.readonly                   # RESTRICTED
https://www.googleapis.com/auth/documents.readonly
https://www.googleapis.com/auth/spreadsheets.readonly
https://www.googleapis.com/auth/presentations.readonly
https://www.googleapis.com/auth/chat.spaces.readonly
https://www.googleapis.com/auth/chat.memberships.readonly
https://www.googleapis.com/auth/chat.messages.readonly
https://www.googleapis.com/auth/chat.users.readstate.readonly
https://www.googleapis.com/auth/contacts.readonly
https://www.googleapis.com/auth/directory.readonly
https://www.googleapis.com/auth/userinfo.email
```

Every scope is read-only by design. `gmail.readonly` and `drive.readonly` are
Google **restricted** scopes: publishing externally with them requires app
verification plus an annual third-party (CASA) security assessment. Internal
mode skips both.

Scope changes never reach existing connections — tokens carry whatever was
granted at consent time. After changing this list, users must disconnect and
reconnect.

---

## 5. Environment variables

No new variables — the connectors reuse the existing Google OAuth client:

| Variable | Purpose |
|---|---|
| `APP_GOOGLE_CLIENT_ID` | OAuth client id |
| `APP_GOOGLE_CLIENT_SECRET` | OAuth client secret |
| `APP_API_BASE_URL` | Must match the redirect URIs above exactly |
| `APP_FRONTEND_BASE_URL` | Where the callback returns the browser |
| `APP_ENCRYPTION_KEY` | Fernet key; encrypts stored refresh tokens |

The authorize endpoint returns **503** when the client id or secret is missing,
rather than handing Google an empty `client_id`.

**Telegram** additionally needs `FLEETMULE_API_BASE_URL` and
`FLEETMULE_BOT_KEY` on the bot. The bot container holds no Google secrets — it
fetches short-lived access tokens from the API per request.

---

## 6. Verify

1. Open **Settings → Integrations**, click **Connect** on Google Calendar, and
   complete consent. You should land back on Settings with a success toast and
   "Connected as you@example.com".
2. In web chat, ask **"What's on my calendar today?"**
3. In a Telegram **DM**, ask the same. In a **group chat**, ask again — Molly
   must decline and point to a DM (personal data never renders to an audience).

Expected latency: about 2–3s to open the per-turn MCP session, plus 0.5–6.5s
per tool call.

---

## Troubleshooting

Symptoms and what they actually mean, in the order you are likely to hit them.

### `redirect_uri_mismatch` on the Google consent screen
The product's callback URI is missing or differs from `APP_API_BASE_URL`.
See [section 2](#2-redirect-uris). Compare character by character — scheme,
port, and trailing path all matter.

### Connection looks healthy, but every query fails
Molly says the product "did not respond" or refuses access while Settings shows
a green connection. **The product's MCP API is not enabled** —
[section 1](#1-enable-the-mcp-apis).

To confirm, mint a token and call a real tool. The readable error only appears
in a `tools/call` result; `tools/list` returns HTTP 403 with a *valid* body and
no error text at all:

```bash
curl -s -X POST https://calendarmcp.googleapis.com/mcp/v1 \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call",
       "params":{"name":"list_calendars","arguments":{}}}'
```

A disabled API answers with `"<Product> MCP API has not been used in project N
before or it is disabled"` inside `result.content[].text`.

### Connection flips to "reconnect needed" every week
`invalid_grant` — Google expired the refresh token. This is the **Testing mode**
7-day limit. Reconnecting restores it; switching to **Internal** stops it
permanently ([section 3](#3-consent-screen-mode)).

### Consent succeeds but the browser shows an error page
Every callback failure redirects back to Settings with a `connect_error` query
parameter, so a bare error page means the API process itself was unhealthy —
check that it is running and reachable at `APP_API_BASE_URL`.

### Molly says a product is not connected when it is
Check the product, not the account: connections are **per product**. Connecting
Drive does not connect Docs. Also confirm the request is a DM — group chats are
refused by design.

---

## Design notes

- **Read-only end to end.** Only read scopes are requested, and the agent layer
  filters each server's tool list to a read-only allowlist. A compromise of
  either layer alone still cannot write to a user's account.
- **Per-user, not per-carrier.** The linked account belongs to the person, so
  nothing is shared across a carrier and no admin can use someone else's
  connection.
- **Refresh tokens never leave the API.** They are Fernet-encrypted at rest;
  agents only ever receive short-lived access tokens.
- **DM only.** Personal Google data is never rendered into a group
  conversation, and the refusal happens before any connection lookup so it does
  not disclose what a user has connected.
- **Not exposed to Molly.** None of the connection-management endpoints carry
  `agent:*` tags, so the assistant cannot list, mint tokens for, or sever
  connections.
