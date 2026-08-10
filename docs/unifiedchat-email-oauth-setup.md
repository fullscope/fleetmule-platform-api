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

## Prerequisites

- `APP_API_BASE_URL` must be set to a **browser-reachable HTTPS** host, because
  the provider redirects the operator's browser to it. In local development this
  is typically an ngrok/tunnel URL; in production it's the public API domain.
- A privacy policy URL and terms URL on a domain you control (Google requires
  them before it will let you request the Gmail scope).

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
2. **APIs & Services → Library** → enable the **Gmail API**.
3. **Google Auth Platform** (older consoles call this "OAuth consent screen"):
   - **Branding** — app name, user support email, logo, homepage, privacy
     policy and terms URLs, and `fleetmule.com` under authorized domains.
   - **Audience** — choose **External**; carriers sign in from outside your
     organization. Add test users here while the app is in Testing status.
   - **Data access → Add scopes** — add exactly these three:
     - `openid`
     - `.../auth/userinfo.email`
     - `https://mail.google.com/`
4. **Clients → Create client** → application type **Web application**.
   - **Authorized redirect URIs** — add the URI above (dev and prod).
   - Leave **Authorized JavaScript origins** empty; the code exchange is
     server-side, so no browser origin ever calls Google directly.
5. Copy the **Client ID** and **Client secret**.

### ⚠️ `https://mail.google.com/` is a restricted scope

This is the item most likely to hold up a production rollout, so plan for it
early:

- While the app's publishing status is **Testing**, you are capped at 100 test
  users **and refresh tokens expire after 7 days**. Connected mailboxes stop
  polling a week after they're linked. That's workable for an internal pilot and
  not workable for customers.
- To publish, Google requires OAuth app verification **plus an annual CASA
  (Cloud Application Security Assessment) Tier 2 assessment** performed by a
  third-party assessor. Expect weeks of lead time and a recurring fee.

There is no narrower alternative: the `gmail.*` scopes grant REST API access
only and cannot drive IMAP or SMTP. `https://mail.google.com/` is the only
Google scope that does.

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
   permissions**: `openid`, `email`, `offline_access`.
4. *Optional* — declare the Exchange scopes too (see below): **Add a permission
   → APIs my organization uses** → **Office 365 Exchange Online** → **Delegated
   permissions** → `IMAP.AccessAsUser.All` and `SMTP.Send`. It is *not* under
   the "Microsoft APIs" tab.
5. Copy the **Application (client) ID**.

### Office 365 Exchange Online isn't in the list

Expected in many tenants, and not a blocker. "APIs my organization uses" only
shows resources that have a service principal in the directory; Exchange Online
(`00000002-0000-0ff1-ce00-000000000000`) gets one when the tenant is licensed
for Exchange. Azure-only or unlicensed tenants have none, so the search comes up
empty. (Searching the app id instead of the name sometimes finds it when the
name doesn't.)

The connect flow works regardless. Consent runs against the v2.0 endpoint with
dynamic consent, so the granted scopes are the ones in the authorize URL —
`https://outlook.office.com/IMAP.AccessAsUser.All` and `.../SMTP.Send`, listed
in `src/services/unifiedchat_service/email_oauth.py` — not the portal's
declaration. The declaration matters only for granting tenant-wide admin consent
up front, in a directory whose policy requires an administrator to approve.

To make the API appear, provision the service principal first:

```bash
az ad sp create --id 00000002-0000-0ff1-ce00-000000000000
# or: Connect-MgGraph -Scopes Application.ReadWrite.All
#     New-MgServicePrincipal -AppId 00000002-0000-0ff1-ce00-000000000000
```

### ⚠️ OAuth does not bypass the tenant's SMTP AUTH switch

Microsoft disables SMTP AUTH by default. A carrier's Exchange administrator may
need to enable it for the mailbox being connected:

```powershell
Set-CASMailbox -Identity dispatch@carrier.com -SmtpClientAuthenticationDisabled $false
```

The failure mode is asymmetric and confusing without this context: consent
succeeds and **incoming mail works**, while every outbound send fails with SMTP
535. Worth stating plainly in customer-facing setup notes.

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
2. In the web app: inbox settings → **Email** tab → **Connect Gmail**. The popup
   should complete and the card should read "Gmail connected — `<address>`".
3. Send a message from the conversation view, reply to it from an external
   mailbox, and confirm the reply is ingested on the next IMAP poll.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| No Connect buttons in the modal | Client id/secret blank, or `APP_API_BASE_URL` unset |
| `redirect_uri_mismatch` at the provider | Registered URI differs from `APP_API_BASE_URL` + the callback path — compare character by character, including scheme |
| "The provider didn't grant offline access" | Google returned no refresh token on a re-consent. Remove Fleetmule from the account's connected apps, then retry |
| "This connection link has expired" | The signed `state` is older than 10 minutes, or `SECRET_KEY` changed between starting and finishing the flow |
| Popup closes with a generic failure | Check the API log for `email_oauth_exchange_failed` |
| Mail arrives but sending fails (SMTP 535) | Microsoft: SMTP AUTH disabled for that mailbox (see above) |
| "Office 365 Exchange Online" absent from the Azure API picker | No Exchange service principal in that tenant — optional, see above |
| Connected mailbox stops polling after ~7 days | Google app still in Testing publishing status |
| All Outlook inboxes stop working at once | Azure client secret expired |

## How it works, briefly

- Consent is bound to a saved, carrier-scoped inbox. Connecting from the create
  form saves the inbox first so the grant has something to attach to.
- The callback is unauthenticated by necessity — a provider redirect carries no
  bearer token — so authorization rests entirely on a signed, 10-minute `state`
  that names the inbox and the initiating user, plus a re-check of the
  `inboxes.manage` permission at callback time.
- Only the refresh token matters long-term. Access tokens are minted on demand
  and cached until shortly before expiry; IMAP and SMTP authenticate with SASL
  XOAUTH2.
- Tokens are encrypted at rest with the platform Fernet key
  (`APP_ENCRYPTION_KEY`) alongside the rest of the channel config, and are never
  returned to the browser.
- Connecting sets `server_type` to `gmail`/`outlook`, so IMAP/SMTP endpoints
  resolve from the same preset table the manual form uses.
- Manual username/password configuration is unaffected. Disconnecting a mailbox
  revokes the grant where the provider supports it (Google), clears it locally,
  and returns the inbox to the manual form with the address pre-filled.
