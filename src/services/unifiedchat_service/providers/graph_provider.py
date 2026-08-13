"""Microsoft Graph provider for mailboxes connected through Microsoft OAuth.

Outlook and Microsoft 365 mailboxes used to be reached over IMAP/SMTP with
XOAUTH2.  That worked, but it inherited two Exchange problems that have nothing
to do with our integration: a tenant administrator can disable SMTP AUTH
mailbox-wide — producing the memorable failure where consent succeeds, incoming
mail flows, and every outbound send dies with SMTP 535 — and Microsoft has been
steadily retiring basic mail-protocol access.  Graph is unaffected by both, so
a connected Microsoft mailbox now uses::

    https://graph.microsoft.com/Mail.Read    poll the inbox
    https://graph.microsoft.com/Mail.Send    send a reply

mirroring what ``gmail_provider`` does for Google.  IMAP/SMTP stays exactly as
it was for self-hosted servers and any mailbox configured with a password.

Sync position is the ``receivedDateTime`` of the last ingested message, plus
the ids taken at that exact second.  Graph's delta queries look like the better
analogue of Gmail's ``historyId``, but a delta re-reports a message whenever it
changes — a read-state flip is enough — and nothing downstream de-duplicates on
``source_id``, so a delta would turn "someone opened an email in Outlook" into a
duplicate conversation entry.  A timestamp only moves forward.

The ids are what make a timestamp usable at all: Graph reports
``receivedDateTime`` truncated to whole seconds while filtering against the
full-precision value Exchange stored, so ``gt`` its own watermark hands the
last message straight back.  See
``inbox_channels.get_email_graph_seen_ids``.

Blocking by design (``httpx.Client``): every entry point runs inside
``asyncio.to_thread``, matching the providers it stands alongside.
"""

from __future__ import annotations

import asyncio
import base64
import email
import time
from typing import Any
from urllib.parse import quote, urlencode

import httpx
import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.email_oauth import ensure_access_token
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    get_channel_config,
    get_email_graph_received,
    get_email_graph_seen_ids,
    set_email_graph_received,
    uses_graph_api,
)
from src.services.unifiedchat_service.providers.email_mime import (
    build_outbound_message,
    parse_inbound_message,
    serialize_message,
)

logger = structlog.get_logger(__name__)

_API_ROOT = "https://graph.microsoft.com/v1.0/me"

# Cap a single poll so one busy mailbox can't monopolise the worker. Matches
# the other providers' per-poll ceiling.
_MAX_MESSAGES_PER_POLL = 50

_HTTP_TIMEOUT_SECONDS = 30.0

# Where a mailbox with no history starts. Any real message is newer, so the
# first arrival after connecting an empty mailbox is ingested rather than
# silently skipped by a "now"-based baseline that a clock skew could overshoot.
_EPOCH = "1970-01-01T00:00:00Z"

# Reading back a sent message (see :func:`_sent_message_facts`). Exchange files
# the Sent Items copy asynchronously, so the first read can miss; a short retry
# covers that without holding the send open for long. The window is the number
# of recent sent messages scanned — comfortably more than one mailbox can send
# in the second it takes to look, while staying one cheap ``$top`` read.
_SENT_LOOKUP_ATTEMPTS = 3
_SENT_LOOKUP_DELAY_SECONDS = 0.5
_SENT_LOOKUP_WINDOW = 10


class GraphApiError(Exception):
    """Raised when Microsoft Graph rejects a request."""


def has_graph_api_config(inbox: UcInbox) -> bool:
    """Return True when this inbox can be polled/sent through Graph."""
    if not uses_graph_api(inbox):
        return False
    return bool(get_channel_config(inbox, CHANNEL_EMAIL).get("username"))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _url(path: str, params: dict[str, Any] | None = None) -> str:
    """Build a Graph URL, encoding the query the way OData expects.

    Spaces become ``%20`` rather than ``+``: a ``$filter`` is an expression with
    literal spaces in it (``receivedDateTime gt 2026-01-01T00:00:00Z``), and
    ``+`` only means a space by form-encoding convention — which is not a
    convention an OData parser is obliged to share.  ``$``, ``,`` and ``:`` stay
    literal so the query reads as Microsoft's own documentation writes it.
    """
    url = f"{_API_ROOT}{path}"
    if not params:
        return url
    return f"{url}?{urlencode(params, safe='$,:', quote_via=quote)}"


def _message_path(message_id: str, suffix: str = "") -> str:
    """Return the path for one message, with the id safe to sit in a URL.

    Graph message ids are long base64-flavoured strings that can legitimately
    contain ``/``, ``+`` and ``=``. Interpolated raw, a ``/`` would silently
    split the path into a different resource.
    """
    return f"/messages/{quote(message_id, safe='')}{suffix}"


def _send_request(
    method: str,
    url: str,
    access_token: str,
    *,
    json: dict[str, Any] | None = None,
    content: bytes | None = None,
    content_type: str | None = None,
) -> httpx.Response:
    """Issue one authenticated Graph call and raise on a non-2xx response."""
    headers = {"Authorization": f"Bearer {access_token}"}
    if content_type:
        headers["Content-Type"] = content_type
    with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = client.request(
            method, url, headers=headers, json=json, content=content
        )
    if response.status_code >= 400:
        # Graph error bodies echo the request; carry only the bounded ``code``
        # so a token or address can't reach the logs. ``ErrorAccessDenied`` and
        # the AADSTS consent codes are the whole diagnosis when a mailbox
        # connected under the old Exchange scopes has not been reconnected.
        try:
            code = str((response.json().get("error") or {}).get("code") or "")
        except ValueError:
            code = ""
        detail = f" — {code}" if code else ""
        raise GraphApiError(
            f"Graph rejected {method} {url.removeprefix(_API_ROOT) or '/'} "
            f"({response.status_code}){detail}"
        )
    return response


def _request(
    method: str,
    path: str,
    access_token: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call Graph and return the decoded JSON body."""
    response = _send_request(method, _url(path, params), access_token, json=json)
    if not response.content:
        return {}
    try:
        return response.json()
    except ValueError as exc:
        raise GraphApiError(f"Graph returned a non-JSON body for {path}") from exc


def fetch_account_email(access_token: str) -> str:
    """Return the mailbox address behind ``access_token``.

    Called once, at consent time, to learn what a connected mailbox is called.
    ``mail`` is the primary SMTP address — the one Graph stamps on outgoing
    mail — and ``userPrincipalName`` covers a mailbox whose ``mail`` attribute
    the tenant never populated. Both have to be named in ``$select``: Graph
    returns the default property set otherwise, and a ``$select`` naming only
    ``mail`` leaves the second read below nothing to find.

    Needs ``User.Read``; without it Graph refuses ``/me`` outright and the
    caller falls back to the grant's ``id_token`` claims.
    """
    try:
        profile = _request(
            "GET", "", access_token, params={"$select": "mail,userPrincipalName"}
        )
    except GraphApiError:
        logger.warning("graph_profile_lookup_failed", exc_info=True)
        return ""
    for key in ("mail", "userPrincipalName"):
        value = profile.get(key)
        if isinstance(value, str) and "@" in value:
            return value
    return ""


# ---------------------------------------------------------------------------
# Incoming
# ---------------------------------------------------------------------------


def _baseline(inbox: UcInbox, access_token: str) -> list[dict]:
    """Anchor the watermark at the newest message without ingesting anything.

    The message's id is recorded along with its timestamp: the incremental
    query below is inclusive of the watermark second, so without it the very
    message this poll deliberately skipped would arrive as new on the next one.
    """
    body = _request(
        "GET",
        "/mailFolders/inbox/messages",
        access_token,
        params={
            "$top": 1,
            "$orderby": "receivedDateTime desc",
            "$select": "id,receivedDateTime",
        },
    )
    messages = body.get("value") or []
    newest = messages[0] if messages else {}
    received_at = str(newest.get("receivedDateTime") or "")
    set_email_graph_received(
        inbox,
        received_at or _EPOCH,
        str(newest.get("id") or "") if received_at else "",
    )
    return []


def _list_new_messages(access_token: str, since: str) -> list[dict]:
    """Return inbox messages from the watermark second onward, oldest first.

    ``ge`` rather than ``gt`` because the watermark names a second, not an
    instant: Graph truncates the ``receivedDateTime`` it reports, so a message
    that arrived at ``…:02.4`` is stored under a watermark of ``…:02Z`` and
    everything still to come in that second is ``gt``-invisible only by
    accident.  Asking for the whole second and discarding the ids already taken
    is the exact filter; ``fetch_new_messages`` applies the second half.
    """
    body = _request(
        "GET",
        "/mailFolders/inbox/messages",
        access_token,
        params={
            "$filter": f"receivedDateTime ge {since}",
            "$orderby": "receivedDateTime",
            "$top": _MAX_MESSAGES_PER_POLL,
            "$select": "id,receivedDateTime,conversationId",
        },
    )
    return [m for m in (body.get("value") or []) if m.get("id")]


def _fetch_mime(access_token: str, message_id: str) -> bytes:
    """Return one message's raw RFC 822 bytes.

    ``$value`` hands back the original MIME rather than Graph's parsed JSON
    shape, so the same parser serves this transport, IMAP and Gmail alike.
    """
    response = _send_request(
        "GET", _url(_message_path(message_id, "/$value")), access_token
    )
    return response.content


def fetch_new_messages(inbox: UcInbox) -> list[dict]:
    """Return canonical payloads for mail that arrived after the watermark.

    Mirrors the other two providers: blocking, mutates ``inbox`` in memory
    (watermark and any renewed access token) for the caller to persist, and
    returns ``[]`` on the first poll after anchoring the watermark at the newest
    message rather than ingesting the mailbox's history.  Each payload carries
    the ``graph_received_at`` and ``graph_message_id`` the caller advances the
    watermark with once it is processed.
    """
    if not has_graph_api_config(inbox):
        return []
    # Minted before any API call so a refresh failure surfaces as a config
    # error rather than a confusing 401 mid-sync.
    access_token = ensure_access_token(inbox)[0]

    since = get_email_graph_received(inbox)
    if not since:
        return _baseline(inbox, access_token)

    # The query is inclusive of the watermark second, so its own messages come
    # back every poll; these are the ones already ingested from it.
    already_seen = set(get_email_graph_seen_ids(inbox))

    payloads: list[dict] = []
    for message in _list_new_messages(access_token, since):
        message_id = str(message["id"])
        if message_id in already_seen:
            continue
        received_at = str(message.get("receivedDateTime") or "")
        if not received_at:
            # Without a timestamp the watermark could not advance past this
            # message, so every later poll would re-deliver it.
            logger.warning(
                "graph_message_missing_timestamp",
                inbox_id=inbox.id,
                graph_message_id=message_id,
            )
            continue
        raw = _fetch_mime(access_token, message_id)
        if not raw:
            continue
        payload = parse_inbound_message(
            email.message_from_bytes(raw),
            inbox=inbox,
            provider="graph",
            thread_id=str(message.get("conversationId") or ""),
        )
        payload["graph_received_at"] = received_at
        payload["graph_message_id"] = message_id
        payloads.append(payload)
    return payloads


# ---------------------------------------------------------------------------
# Outgoing
# ---------------------------------------------------------------------------


class GraphSendResult:
    """Mirrors the other senders' result so ``SendEmailService`` needs no branch.

    ``message_id`` is the RFC 822 ``Message-ID`` the recipient received and
    ``thread_id`` the Exchange ``conversationId`` their reply will arrive on —
    both read back from the sent copy, falling back to the composed id and an
    empty thread when the copy can't be found. See :func:`_sent_message_facts`.
    """

    def __init__(
        self,
        message_id: str,
        *,
        thread_id: str = "",
        oauth_token_refreshed: bool = False,
    ) -> None:
        self.message_id = message_id
        self.id = message_id
        self.thread_id = thread_id
        self.oauth_token_refreshed = oauth_token_refreshed


def _recipient_addresses(message: dict[str, Any]) -> set[str]:
    """Return the lower-cased ``toRecipients`` addresses on a Graph message."""
    out: set[str] = set()
    for recipient in message.get("toRecipients") or []:
        address = ((recipient or {}).get("emailAddress") or {}).get("address")
        if address:
            out.add(str(address).strip().lower())
    return out


def _sent_message_facts(
    access_token: str, composed_id: str, *, to: str, subject: str
) -> tuple[str, str]:
    """Return ``(delivered_message_id, conversation_id)`` for a just-sent message.

    ``/sendMail`` answers ``202`` with an empty body, so the only way to learn
    what Exchange actually did with the message is to read the copy it files in
    Sent Items.  That matters beyond the audit trail: a compliance reply is
    correlated back to its PEV request or insurance notice by the ``Message-ID``
    the recipient quotes and by the conversation their answer lands in, and
    neither is knowable from the send call — see
    ``fleetmule_core.services.compliance_correlation``.

    Creating a draft first would hand both back directly, but ``POST
    /me/messages`` writes into the mailbox and Graph gates it behind
    ``Mail.ReadWrite``; reading Sent Items needs only the ``Mail.Read`` this
    integration already holds, so no mailbox has to reconsent.

    Matching is by the composed ``Message-ID`` when Exchange preserved it, else
    by subject and recipient among the newest sent messages — Exchange may
    stamp its own id on the way out, and then the composed one names nothing.

    Best-effort, and deliberately catching everything: the copy is filed
    asynchronously so the read is retried briefly and then given up on, and a
    read that fails outright — a refused scope, a dropped connection — must not
    escape.  The message is already delivered by the time this runs, and the
    caller above turns any exception into "failed to send", which would invite
    a retry that sends it twice.  Returning ``("", "")`` costs the fidelity of
    one record instead.
    """
    wanted_to = to.strip().lower()
    for attempt in range(_SENT_LOOKUP_ATTEMPTS):
        if attempt:
            time.sleep(_SENT_LOOKUP_DELAY_SECONDS)
        try:
            body = _request(
                "GET",
                "/mailFolders/sentitems/messages",
                access_token,
                params={
                    "$top": _SENT_LOOKUP_WINDOW,
                    "$orderby": "sentDateTime desc",
                    "$select": (
                        "internetMessageId,conversationId,subject,toRecipients"
                    ),
                },
            )
        except Exception:
            logger.warning("graph_sent_message_lookup_failed", exc_info=True)
            return "", ""
        messages = body.get("value") or []
        by_id = [
            m for m in messages if str(m.get("internetMessageId") or "") == composed_id
        ]
        by_envelope = [
            m
            for m in messages
            if str(m.get("subject") or "") == subject
            and wanted_to in _recipient_addresses(m)
        ]
        match = (by_id or by_envelope or [None])[0]
        if match is not None:
            return (
                str(match.get("internetMessageId") or ""),
                str(match.get("conversationId") or ""),
            )
    logger.warning("graph_sent_message_not_found", to=to)
    return "", ""


class GraphEmailService:
    """Send outbound email through the inbox's Microsoft mailbox."""

    async def send_unifiedchat_email(
        self,
        inbox: UcInbox,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
    ) -> tuple[GraphSendResult, list[dict] | None]:
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        username = cfg.get("username") or ""
        if not username:
            raise GraphApiError("Inbox has no connected Microsoft account")

        msg, composed_id, sent_attachments = build_outbound_message(
            from_address=cfg.get("from_address") or username,
            from_name=cfg.get("from_name") or "",
            to=to,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )

        result = await asyncio.to_thread(
            self._send_sync, inbox, msg, composed_id, to=to, subject=subject
        )
        logger.info(
            "graph_email_sent",
            inbox_id=inbox.id,
            to=to,
            message_id=result.message_id,
            thread_id=result.thread_id,
        )
        return result, sent_attachments

    @staticmethod
    def _send_sync(
        inbox: UcInbox, msg, composed_id: str, *, to: str, subject: str
    ) -> GraphSendResult:
        """Hand the composed MIME to ``/sendMail``, then read the sent copy.

        The tempting alternative — create the message, then send it — is the
        one thing a send-only grant cannot do.  ``POST /me/messages`` writes a
        draft into the mailbox, so Graph gates it behind ``Mail.ReadWrite`` and
        answers ``403 ErrorAccessDenied`` to the ``Mail.Read``/``Mail.Send``
        pair this integration consents to.

        Its appeal was the ``internetMessageId`` and ``conversationId``
        Exchange assigns, which ``/sendMail`` never reports back: it answers
        202 with an empty body, and the header we composed may have been
        replaced in flight.  Both are read from the Sent Items copy instead —
        the same two facts for the ``Mail.Read`` scope already granted.  They
        are what lets a compliance reply be tied to the request it answers, so
        falling back to the composed id (as this did before) quietly narrowed
        every Outlook mailbox to the weakest correlation route.

        Blocking (token refresh + one send + up to a few short reads); mutates
        ``inbox`` in memory when the access token is renewed, which the
        returned ``oauth_token_refreshed`` flag tells the caller to persist.
        """
        access_token, refreshed = ensure_access_token(inbox)
        _send_request(
            "POST",
            _url("/sendMail"),
            access_token,
            content=base64.b64encode(serialize_message(msg)),
            content_type="text/plain",
        )
        delivered_id, conversation_id = _sent_message_facts(
            access_token, composed_id, to=to, subject=subject
        )
        return GraphSendResult(
            delivered_id or composed_id,
            thread_id=conversation_id,
            oauth_token_refreshed=refreshed,
        )


__all__ = [
    "GraphApiError",
    "GraphEmailService",
    "GraphSendResult",
    "fetch_account_email",
    "fetch_new_messages",
    "has_graph_api_config",
]
