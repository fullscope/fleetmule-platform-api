# One-click mailbox connection — OAuth app setup

How to register the Google and Microsoft OAuth apps that let a carrier connect
their mailbox to a UnifiedChat inbox by clicking **Connect Gmail** /
**Connect Outlook**, instead of typing a username, app password and IMAP/SMTP
host names.

Both apps are **platform-owned** — one Google Cloud OAuth client and one Azure
app registration for the whole product. Carriers never see these credentials;
they only grant consent to their own mailbox. A single redirect URI covers every
carrier and every inbox, because the routing information travels in a signed
`state` parameter rather than in the URL.

Until these are configured the feature is invisible: the Connect buttons don't
render and the inbox settings modal behaves exactly as it did before, with the
manual IMAP/SMTP form alone. You can also ship one provider at a time — leave a
provider's client id/secret blank and only the other button appears.

Two things to enable per provider before any of this works: the **Gmail API**
on the Google Cloud project, and the **Mail.Read**/**Mail.Send** Graph
permissions on the Azure app. Both are covered below.

## Which transport a mailbox uses

Connecting a mailbox does not imply IMAP/SMTP. **A mailbox connected by consent
is always driven through that provider's own API**, and IMAP/SMTP is reserved
for mailboxes configured with a username and password:

| Mailbox | Reads / sends via | Why |
| --- | --- | --- |
| Gmail, connected via OAuth | Gmail REST API | Its mail-protocol scope, `https://mail.google.com/`, also grants deleting mail and rewriting settings — far past what we do, and rejected on review |
| Outlook / Microsoft 365, connected via OAuth | Microsoft Graph | Exchange's IMAP/SMTP permissions are subject to a tenant-level SMTP AUTH switch, and Microsoft keeps narrowing basic auth |
| Gmail or Outlook, username + app password | IMAP + SMTP | No OAuth grant involved at all |
| Any other server, username + password | IMAP + SMTP | The original manual path |

In both API cases the scopes say exactly what the product does — read a
message, send a message — which is what makes them defensible under review and
independent of a tenant's mail-protocol policy.

Everything downstream of the transport is identical: the same parsed RFC 822
payloads, the same conversations, the same attachment handling.
`providers/__init__.py` makes the choice; nothing else in the codebase needs to
know.

## Prerequisites

- `APP_API_BASE_URL` must be set to a **browser-reachable HTTPS** host, because
  the provider redirects the operator's browser to it. In local development this
  is typically an ngrok/tunnel URL; in production it's the public API domain.
- A privacy policy URL and terms URL on a domain you control (Google requires
  them before it will let you request the Gmail scopes).

## The redirect URI

Both consoles must register this **character-exact** string:

```
<APP_API_BASE_URL>/api/v1/unifiedchat/inboxes/email-oauth/callback
```

Examples:

```
https://api.fleetmule.com/api/v1/unifiedchat/inboxes/email-oauth/callback
https://<your-tunnel>.ngrok-free.dev/api/v1/unifiedchat/inboxes/email-oauth/callback
```

Register the development **and** production URIs on the same client — both
consoles accept a list, so you don't need a separate app per environment. A
mismatch (wrong scheme, a trailing slash, a stale tunnel host) is the single
most common cause of a failed connection.

---

## Google Cloud

1. Go to **console.cloud.google.com** and select or create the project.
2. **APIs & Services → Library** → enable the **Gmail API**. Not optional and
   not merely for the consent screen — every read and send for a connected
   Gmail mailbox is a Gmail API call, so a disabled API means consent succeeds
   and the mailbox then does nothing.
3. **Google Auth Platform** (older consoles call this "OAuth consent screen"):
   - **Branding** — app name, user support email, logo, homepage, privacy
     policy and terms URLs, and `fleetmule.com` under authorized domains.
   - **Audience** — choose **External**; carriers sign in from outside your
     organization. Add test users here while the app is in Testing status.
   - **Data access → Add scopes** — the list is **per project**, not per
     client, so it must cover every Google flow this project runs, not just the
     mailbox connect:
     - `https://www.googleapis.com/auth/gmail.readonly` — mailbox connect
     - `https://www.googleapis.com/auth/gmail.send` — mailbox connect
     - `openid` — carrier "Sign in with Google"
     - `https://www.googleapis.com/auth/userinfo.email` — carrier sign-in, MCP
     - `https://www.googleapis.com/auth/userinfo.profile` — carrier sign-in
       (`sync_user_with_db` reads `given_name` and `picture`)
4. **Clients → Create client** → application type **Web application**.
   - **Authorized redirect URIs** — add the URI above (dev and prod).
   - Leave **Authorized JavaScript origins** empty; the code exchange is
     server-side, so no browser origin ever calls Google directly.
5. Copy the **Client ID** and **Client secret**.

### ⚠️ Keep the console list and the code in exact string agreement

Google's verification review compares the scopes in your authorization URIs
against the Data Access list **as literal strings**, and a mismatch either way
stalls the review:

- A scope the code requests but the console doesn't list reads as an
  undeclared request. This is why `userinfo.profile` has to appear above even
  though only the login flow uses it.
- Convenience aliases don't match. Request
  `https://www.googleapis.com/auth/userinfo.email`, never the `email`
  shorthand, even though Google resolves the two identically at runtime.

The authoritative lists in code are `_GOOGLE.scopes` in
`src/services/unifiedchat_service/email_oauth.py` (mailbox connect),
`client_kwargs` in `src/api/v1/endpoints/auth.py` (sign-in) and
`required_scopes` in `src/main.py` (MCP).

### ⚠️ `gmail.readonly` is a restricted scope

This is the item most likely to hold up a production rollout, so plan for it
early:

- While the app's publishing status is **Testing**, you are capped at 100 test
  users **and refresh tokens expire after 7 days**. Connected mailboxes stop
  polling a week after they're linked. That's workable for an internal pilot and
  not workable for customers.
- To publish, Google requires OAuth app verification **plus an annual CASA
  (Cloud Application Security Assessment) Tier 2 assessment** performed by a
  third-party assessor. Expect weeks of lead time and a recurring fee.

Reading a user's mail is restricted under every Gmail scope, so CASA is
unavoidable while inbound Gmail is a feature; `gmail.send` alone is merely
*sensitive*. What the narrower pair does buy is a defensible answer to the
reviewer's standing question — why a broader scope isn't needed — because
these two match the product surface exactly.

### Why Gmail doesn't use IMAP/SMTP

Reaching Gmail over IMAP or SMTP requires `https://mail.google.com/`, which
also authorises deleting mail and rewriting account settings. UnifiedChat polls
for new messages and sends replies, so that scope is far broader than the
feature, and Google's least-privilege review declines it on exactly that
ground — its own guidance is to migrate to the Gmail API for granular scopes.

So Google-connected mailboxes are driven through the Gmail REST API
(`providers/gmail_provider.py`). Gmail over IMAP still works for operators who
configure a username and app password by hand — that path involves no OAuth
grant and no Google review.

Microsoft reached the same destination by a different road; see
[Why Graph rather than IMAP/SMTP](#why-graph-rather-than-imapsmtp).

### Gmail mailboxes connected before the switch

Transport is chosen from `oauth_provider` alone — the scopes recorded on the
grant are stored but never consulted — so **every already-connected Gmail inbox
moves to the REST API on deploy, with no reconnect**. That works because the
old `https://mail.google.com/` grant is a superset of the new pair: the same
token authorises the API calls. (Outlook is the opposite case; see the Azure
section.)

Two consequences worth planning for:

- **A one-poll gap.** Those inboxes have no `gmail_history_id` yet, so their
  first Gmail poll baselines at the mailbox head, exactly as a fresh connection
  does. Mail that arrived between the final IMAP poll and that first API poll
  is skipped rather than duplicated. Deploying outside business hours keeps the
  window empty.
- **The broad grant survives until a reconnect.** Existing carriers keep
  holding `https://mail.google.com/` on their tokens even though nothing
  requests it any more; only re-consenting narrows them. Nothing breaks either
  way, but if the goal is that no live token carries the restricted scope, plan
  a reconnect prompt for those carriers.

---

## Azure (Microsoft Entra ID)

1. **portal.azure.com → Microsoft Entra ID → App registrations → New
   registration**.
   - **Supported account types** — *Accounts in any organizational directory and
     personal Microsoft accounts*. This is what lets `MICROSOFT_TENANT=common`
     serve both Microsoft 365 work mailboxes and personal Outlook.com accounts.
     Choosing single-tenant restricts the integration to your own directory.
   - **Redirect URI** — platform **Web**, then the URI above.
2. **Certificates & secrets → New client secret**. Copy the **Value** (not the
   Secret ID) immediately — it is displayed only once.
3. **API permissions → Add a permission → Microsoft Graph → Delegated
   permissions**: `openid`, `email`, `offline_access`, `Mail.Read`, `Mail.Send`.
   All five are under **Microsoft Graph** — there is nothing to add from
   "APIs my organization uses".
4. Copy the **Application (client) ID**.

Consent runs against the v2.0 endpoint with dynamic consent, so what a carrier
actually grants is whatever is in the authorize URL — the list in
`src/services/unifiedchat_service/email_oauth.py`, not the portal declaration.
Declaring the permissions above still matters for granting tenant-wide admin
consent up front, in a directory whose policy requires an administrator to
approve.

### Why Graph rather than IMAP/SMTP

Outlook mailboxes used to connect over IMAP/SMTP with XOAUTH2, using
`https://outlook.office.com/IMAP.AccessAsUser.All` and `.../SMTP.Send`. Two
Exchange behaviours made that a poor foundation, and Graph is subject to
neither:

- **SMTP AUTH is off by default**, and a tenant administrator controls it per
  mailbox. That produced a genuinely confusing failure: consent succeeded,
  incoming mail flowed, and every outbound send died with SMTP 535 — so the
  integration looked half-broken for reasons entirely outside it. Nobody has to
  run `Set-CASMailbox` any more.
- **Those permissions live on Office 365 Exchange Online**, whose service
  principal is absent from Azure-only and unlicensed tenants, so the portal
  often couldn't even show them.

`Mail.Read` and `Mail.Send` are plain Graph delegated permissions, present in
every tenant, and they describe exactly the two things UnifiedChat does.

### ⚠️ Existing Outlook connections must reconnect

**Unlike the Gmail switch, this one is not transparent.** A Microsoft access
token is issued for one resource, and the old grants were consented for
`outlook.office.com` — Azure will not exchange them for a Graph token against a
consent that never covered Graph. The refresh fails with
`invalid_grant`/`consent_required`, the poll logs `imap_poll_fetch_failed`, and
that mailbox stops working until someone clicks **Connect Outlook** again.

Nothing is lost by reconnecting — it lands on the same inbox and re-anchors the
watermark — but every carrier on an Outlook OAuth mailbox needs to be told, so
plan the prompt before deploying rather than after the first support ticket.

### ⚠️ Client secrets expire

Azure client secrets last at most 24 months (the portal defaults to 6). When one
lapses every connected Outlook mailbox stops refreshing its token at once. Set a
renewal reminder well before the expiry date.

---

## Environment variables

```bash
APP_API_BASE_URL=https://api.fleetmule.com          # must already be correct

APP_UNIFIEDCHAT__EMAIL_OAUTH__GOOGLE_CLIENT_ID=...apps.googleusercontent.com
APP_UNIFIEDCHAT__EMAIL_OAUTH__GOOGLE_CLIENT_SECRET=GOCSPX-...
APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_CLIENT_ID=<application-client-id>
APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_CLIENT_SECRET=<secret-value>
APP_UNIFIEDCHAT__EMAIL_OAUTH__MICROSOFT_TENANT=common
```

`MICROSOFT_TENANT` accepts `common` (work and personal accounts), `organizations`
(work only), or a directory id to restrict the integration to a single tenant.

---

## Verifying the setup

1. `GET /api/v1/unifiedchat/inboxes/email-oauth/providers` (authenticated)
   should list the providers you configured and return a `callback_origin`
   matching your API host. An empty `providers` list means the credentials are
   missing or `APP_API_BASE_URL` is unset.
2. In the web app: inbox settings → **Email** tab → **Connect Gmail** or
   **Connect Outlook**. The popup should complete and the card should read
   "<provider> connected — `<address>`".

   How much that address proves differs by provider. Google's comes from a live
   `users.getProfile` call, so seeing it confirms the token *and* the enabled
   Gmail API in one step. Microsoft's normally comes off the `id_token` without
   touching Graph (there is a Graph lookup, but only as a fallback when the
   grant arrives without a usable one), so a connected Outlook card proves only
   that consent succeeded — step 3 is what exercises `Mail.Read`/`Mail.Send`.
3. Send a message from the conversation view, reply to it from an external
   mailbox, and confirm the reply is ingested on the next poll.

   Send the test mail **after** connecting. The first poll only anchors a
   watermark at the newest message — anything already sitting in the mailbox is
   deliberately never ingested, so testing with a pre-existing email looks like
   a broken integration. This applies to all three transports, and is worth
   remembering when recording a verification demo.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| No Connect buttons in the modal | Client id/secret blank, or `APP_API_BASE_URL` unset |
| `redirect_uri_mismatch` at the provider | Registered URI differs from `APP_API_BASE_URL` + the callback path — compare character by character, including scheme |
| "The provider didn't grant offline access" | Google returned no refresh token on a re-consent. Remove Fleetmule from the account's connected apps, then retry |
| "This connection link has expired" | The signed `state` is older than 10 minutes, or `SECRET_KEY` changed between starting and finishing the flow |
| Popup closes with a generic failure | Check the API log for `email_oauth_exchange_failed` |
| Gmail connects but the card shows no address | `users.getProfile` failed — look for `gmail_profile_lookup_failed`. Usually the Gmail API is not enabled on the project |
| Gmail mailbox connects but never ingests anything | Gmail API disabled (`Gmail API rejected … SERVICE_DISABLED`), or you are testing with mail that predates the connection — see step 3 above |
| `Gmail API rejected … PERMISSION_DENIED` on an old inbox | A grant minted before the scopes changed and since narrowed. Disconnect and reconnect that mailbox |
| An Outlook mailbox stopped working right after a deploy | It was connected under the old Exchange scopes and must reconnect — a Microsoft token cannot cross resources. See the Azure section |
| `Graph rejected … ErrorAccessDenied` | The grant lacks `Mail.Read`/`Mail.Send`, or a tenant policy blocks the app. Reconnect; if it recurs, the tenant admin needs to consent |
| `Graph rejected POST /messages (403) — ErrorAccessDenied` on send | Specifically a *draft write*, which `Mail.Send` does not authorise. Sending goes through `/sendMail`; a `/messages` POST means a build predating that fix |
| Outlook mailbox connects but never ingests anything | Same trap as Gmail: you are testing with mail that predates the connection (see step 3), or the grant is missing `Mail.Read` — the card can look healthy either way, since it never called Graph |
| The same Outlook message is added to a conversation on every poll | A watermark predating the seconds-truncation fix, on a worker still running the old code — restart the Celery worker. One further re-fetch per inbox is expected on the first poll after deploying, and is dropped at ingestion (`email_duplicate_skipped`) rather than duplicated |
| An Outlook message never arrives, `graph_message_missing_timestamp` logged | Graph returned a message with no `receivedDateTime`. It is skipped deliberately — the timestamp watermark could not advance past it, so keeping it would re-deliver it on every later poll |
| Mail arrives but sending fails (SMTP 535) | A *password* inbox against a tenant with SMTP AUTH disabled. OAuth-connected Outlook is on Graph and unaffected |
| Connected mailbox stops polling after ~7 days | Google app still in Testing publishing status |
| Gmail inbox silently skips a stretch of mail | `gmail_history_expired` in the log — the mailbox went unpolled past Gmail's ~1 week history retention and re-anchored at the current head |
| All Outlook inboxes stop working at once | Azure client secret expired |

## How it works, briefly

- Consent is bound to a saved, carrier-scoped inbox. Connecting from the create
  form saves the inbox first so the grant has something to attach to.
- The callback is unauthenticated by necessity — a provider redirect carries no
  bearer token — so authorization rests entirely on a signed, 10-minute `state`
  that names the inbox and the initiating user, plus a re-check of the
  `inboxes.manage` permission at callback time.
- Only the refresh token matters long-term. Access tokens are minted on demand
  and cached until shortly before expiry, then sent as bearer tokens to the
  provider's API. Password inboxes hold no token and just log in to IMAP/SMTP.
- Tokens are encrypted at rest with the platform Fernet key
  (`APP_ENCRYPTION_KEY`) alongside the rest of the channel config, and are never
  returned to the browser.
- The transport follows the provider: Google grants drive the Gmail REST API,
  Microsoft grants drive Graph, everything else IMAP/SMTP.
  `inbox_channels.get_mailbox_transport` decides and `providers/__init__.py`
  dispatches, so no worker or send path knows which is in play.
- Sync position is stored per transport — an IMAP UID, a Gmail `historyId`, or
  a Graph `receivedDateTime`. All three start at the newest message on the first
  poll, so connecting an existing mailbox never replays its history into the
  carrier's conversations. The poll advances the watermark after *each*
  processed message, so a failure part-way through a batch resumes rather than
  re-ingesting.
- Graph deliberately uses a timestamp rather than its delta query: a delta
  re-reports a message whenever it changes — a read-state flip is enough — so
  "someone opened an email in Outlook" would become a duplicate conversation
  entry.
- A Graph timestamp names a second, not an instant, and that gap has to be
  closed explicitly: Graph *reports* `receivedDateTime` truncated to whole
  seconds while *filtering* on the full-precision value Exchange stored, so a
  message reported as `10:28:02Z` still satisfies `receivedDateTime gt
  10:28:02Z` — its own watermark. Left alone it re-delivered on every poll,
  duplicating a reply into the carrier's conversation every two minutes. So the
  watermark carries the ids taken at that second alongside it, the query asks
  for the whole second (`ge`), and those ids are skipped. The first poll records
  the id of the message it anchors at for the same reason.
- Ingestion is a second line of defence: an inbound message whose RFC 822
  `Message-ID` this inbox already holds is dropped rather than appended
  (`email_duplicate_skipped`). That covers every transport — a webhook
  redelivery and a resumed poll look the same from here.
- Google grants carry no `id_token` — no identity scope is requested — so the
  connected address comes from `users.getProfile`. Microsoft grants keep
  `openid`/`email` and read it from the `id_token`.
- Both providers replace the `Message-ID` we compose, and only Gmail lets us
  learn the replacement: `messages.send` returns the stored message, so the
  send path reads the delivered value back with `messages.get`. Graph's
  `/sendMail` answers 202 with an empty body, and the way to get an id out of
  it — create the message, then send it — is a *draft write*, which Graph gates
  behind `Mail.ReadWrite`. Paying for one record field with a scope that also
  authorises rewriting and deleting a carrier's mail is the trade this
  integration declines elsewhere, so an Outlook send records the composed id.
  Nothing downstream depends on that id matching: a reply is placed on its
  conversation by the sender's address, and the recipient's own mail client
  threads off the `In-Reply-To`/`References` headers we send, which are
  unaffected.
- None of this touches PEV. Previous-employer verifications are sent by
  `fleetmule_core`'s email service (AgentMail/Resend) and their replies are
  correlated in the AgentMail/Resend webhook task, before UnifiedChat ingestion.
  The mailbox poll path has never run PEV correlation, so no carrier mailbox —
  IMAP, Gmail or Graph — is part of that flow.
- Both API transports read whole RFC 822 messages — Gmail's `format=raw`,
  Graph's `$value` — rather than each provider's parsed JSON shape, so one
  parser serves all three transports and a message means the same thing however
  it arrived.
- Attachments on every own-mailbox transport are uploaded to S3 at fetch time,
  because none of them offers a durable remote store to re-fetch from later.
  Their metadata carries an `s3_key` and no provider reference.
- "Does the carrier's own account carry this mail" is
  `providers.sends_from_own_mailbox`, not `has_smtp_config`. Billing and
  From-domain routing both ask it, and an API mailbox holds no SMTP credentials
  at all — so asking the SMTP predicate would answer backwards for every
  connected Gmail and Outlook inbox.
- Connecting sets `server_type` to `gmail`/`outlook`. Neither API transport
  dials those endpoints and nothing functional depends on it while the grant
  lives; it survives so the provider is named in transport logs.
- Manual username/password configuration is unaffected, and is now the only
  thing IMAP/SMTP serves. Disconnecting a mailbox revokes the grant where the
  provider supports it (Google) and then removes the mailbox configuration
  entirely — grant, address, endpoints, watermarks and the mirrored
  `inbox.email` — leaving the email channel unconfigured. Only the carrier's
  forwarding address survives, because it is derived from the carrier rather
  than the mailbox. Anything the operator wants afterwards, connected or
  manual, is set up from scratch.
