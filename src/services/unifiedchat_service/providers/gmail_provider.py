"""Gmail REST provider for mailboxes connected through Google OAuth.

Gmail is reachable two ways and the choice is forced by OAuth scope, not by
preference.  Talking IMAP/SMTP to Google requires ``https://mail.google.com/``
— a restricted scope that also grants deleting mail and rewriting account
settings, neither of which UnifiedChat does.  The Gmail REST API accepts the
two scopes that match what we actually do::

    https://www.googleapis.com/auth/gmail.readonly   poll the inbox
    https://www.googleapis.com/auth/gmail.send       send a reply

so Google-connected inboxes route through this module and every other mailbox
(Microsoft OAuth, app passwords, self-hosted servers) keeps using
``imap_provider``/``smtp_provider`` unchanged.  Both paths hand the rest of
the system identical payloads — the transports differ, the RFC 822 bytes in
the middle do not (see ``email_mime``).

Sync position is a Gmail ``historyId`` rather than an IMAP UID.  Google prunes
history records after about a week, so a mailbox that goes unpolled for longer
than that gets a 404 on the next incremental sync; :func:`fetch_new_messages`
treats that the way a first poll is treated — re-baseline at the current head
and ingest nothing — so a long outage costs the intervening mail rather than
replaying the entire mailbox into the carrier's conversations.

Blocking by design (``httpx.Client``): every entry point runs inside
``asyncio.to_thread``, matching the IMAP/SMTP providers it stands in for.
"""

from __future__ import annotations

import asyncio
import base64
import email
from typing import Any

import httpx
import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.email_oauth import ensure_access_token
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    describe_email_transport,
    get_channel_config,
    get_email_history_id,
    set_email_history_id,
    uses_gmail_api,
)
from src.services.unifiedchat_service.providers.email_mime import (
    build_outbound_message,
    parse_inbound_message,
    serialize_message,
)

logger = structlog.get_logger(__name__)

_API_ROOT = "https://gmail.googleapis.com/gmail/v1/users/me"

# Cap a single poll so one busy mailbox can't monopolise the worker. Matches
# the IMAP provider's per-poll ceiling.
_MAX_MESSAGES_PER_POLL = 50

_HTTP_TIMEOUT_SECONDS = 30.0


class GmailApiError(Exception):
    """Raised when the Gmail API rejects a request."""


class _HistoryExpired(Exception):
    """Internal: ``startHistoryId`` is older than Gmail's retention window."""


def has_gmail_api_config(inbox: UcInbox) -> bool:
    """Return True when this inbox can be polled/sent through the Gmail API."""
    if not uses_gmail_api(inbox):
        return False
    return bool(get_channel_config(inbox, CHANNEL_EMAIL).get("username"))


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _request(
    method: str,
    path: str,
    access_token: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call the Gmail API and return the decoded body.

    A 404 on the history endpoint is the documented signal that the stored
    ``startHistoryId`` has aged out, so it is raised as :class:`_HistoryExpired`
    for the caller to recover from rather than as a generic failure.
    """
    with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = client.request(
            method,
            f"{_API_ROOT}{path}",
            headers={"Authorization": f"Bearer {access_token}"},
            params=params,
            json=json,
        )
    if response.status_code == 404 and path.startswith("/history"):
        raise _HistoryExpired
    if response.status_code >= 400:
        # Google's error bodies echo the request; carry only the bounded
        # ``status`` code through so a token or address can't reach the logs.
        try:
            status = str((response.json().get("error") or {}).get("status") or "")
        except ValueError:
            status = ""
        detail = f" — {status}" if status else ""
        raise GmailApiError(
            f"Gmail API rejected {method} {path} ({response.status_code}){detail}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise GmailApiError(f"Gmail API returned a non-JSON body for {path}") from exc


def fetch_account_email(access_token: str) -> str:
    """Return the mailbox address behind ``access_token``.

    The IMAP/SMTP flow reads this from the grant's OIDC ``id_token``, but the
    Gmail scopes carry no identity claims and adding ``openid``/``email`` back
    purely to learn the address would widen the consent screen for nothing.
    ``users.getProfile`` is covered by ``gmail.readonly``, which we already
    hold.
    """
    try:
        profile = _request("GET", "/profile", access_token)
    except GmailApiError:
        logger.warning("gmail_profile_lookup_failed", exc_info=True)
        return ""
    address = profile.get("emailAddress")
    return address if isinstance(address, str) else ""


# ---------------------------------------------------------------------------
# Incoming
# ---------------------------------------------------------------------------


def _baseline(inbox: UcInbox, access_token: str) -> list[dict]:
    """Anchor the watermark at the mailbox head without ingesting anything."""
    profile = _request("GET", "/profile", access_token)
    try:
        head = int(profile.get("historyId") or 0)
    except (TypeError, ValueError):
        head = 0
    set_email_history_id(inbox, head)
    return []


def _collect_added_messages(access_token: str, start_history_id: int) -> list[tuple]:
    """Return ``(history_id, message_id)`` for INBOX arrivals after the watermark.

    Gmail may report the same message under several history records, and the
    ``startHistoryId`` record itself can come back in the response, so results
    are filtered to strictly-newer records and de-duplicated on message id —
    keeping the earliest history record for each so a mid-batch failure resumes
    from the right place.
    """
    seen: dict[str, int] = {}
    page_token: str | None = None

    while True:
        params: dict[str, Any] = {
            "startHistoryId": str(start_history_id),
            "historyTypes": "messageAdded",
            "labelId": "INBOX",
        }
        if page_token:
            params["pageToken"] = page_token
        body = _request("GET", "/history", access_token, params=params)

        for record in body.get("history") or []:
            try:
                record_id = int(record.get("id") or 0)
            except (TypeError, ValueError):
                continue
            if record_id <= start_history_id:
                continue
            for added in record.get("messagesAdded") or []:
                message = added.get("message") or {}
                message_id = message.get("id")
                if not message_id:
                    continue
                labels = message.get("labelIds") or []
                # messagesAdded also fires for drafts and for mail the carrier
                # sent; only genuine arrivals belong in a conversation.
                if "INBOX" not in labels or "DRAFT" in labels:
                    continue
                if message_id not in seen or record_id < seen[message_id]:
                    seen[message_id] = record_id

        page_token = body.get("nextPageToken")
        if not page_token or len(seen) >= _MAX_MESSAGES_PER_POLL:
            break

    ordered = sorted(seen.items(), key=lambda kv: kv[1])[:_MAX_MESSAGES_PER_POLL]
    return [(history_id, message_id) for message_id, history_id in ordered]


def fetch_new_messages(inbox: UcInbox) -> list[dict]:
    """Return canonical payloads for mail that arrived after the watermark.

    Mirrors :func:`imap_provider.fetch_new_emails`: blocking, mutates ``inbox``
    in memory (watermark and any renewed access token) for the caller to
    persist, and returns ``[]`` on the first poll after anchoring the
    watermark at the newest message rather than ingesting mailbox history.
    Each payload carries the ``gmail_history_id`` the caller advances to once
    the message is processed.
    """
    if not has_gmail_api_config(inbox):
        return []
    # Minted before any API call so a refresh failure surfaces as a config
    # error rather than a confusing 401 mid-sync.
    access_token = ensure_access_token(inbox)[0]

    last_history_id = get_email_history_id(inbox)
    if last_history_id <= 0:
        return _baseline(inbox, access_token)

    try:
        pending = _collect_added_messages(access_token, last_history_id)
    except _HistoryExpired:
        # Gmail dropped the records we were resuming from. Re-anchor at the
        # head; the alternative — a full sync — would replay the mailbox into
        # the carrier's conversations as if it were all newly arrived.
        logger.warning(
            "gmail_history_expired",
            inbox_id=inbox.id,
            last_history_id=last_history_id,
            **describe_email_transport(inbox),
        )
        return _baseline(inbox, access_token)

    payloads: list[dict] = []
    for history_id, message_id in pending:
        body = _request(
            "GET", f"/messages/{message_id}", access_token, params={"format": "raw"}
        )
        raw = body.get("raw")
        if not raw:
            continue
        try:
            decoded = base64.urlsafe_b64decode(raw)
        except (ValueError, TypeError):
            logger.warning(
                "gmail_message_decode_failed",
                inbox_id=inbox.id,
                gmail_message_id=message_id,
            )
            continue
        payload = parse_inbound_message(
            email.message_from_bytes(decoded),
            inbox=inbox,
            provider="gmail",
            thread_id=str(body.get("threadId") or ""),
        )
        payload["gmail_history_id"] = history_id
        payloads.append(payload)
    return payloads


# ---------------------------------------------------------------------------
# Outgoing
# ---------------------------------------------------------------------------


class GmailSendResult:
    """Mirrors :class:`SmtpSendResult` so ``SendEmailService`` needs no branch.

    ``message_id`` is the RFC 822 ``Message-ID`` as delivered — Gmail replaces
    the one we compose, and reply correlation downstream matches on the header
    the recipient actually sees.
    """

    def __init__(
        self,
        message_id: str,
        *,
        gmail_message_id: str = "",
        thread_id: str = "",
        oauth_token_refreshed: bool = False,
    ) -> None:
        self.message_id = message_id
        self.id = message_id
        self.gmail_message_id = gmail_message_id
        self.thread_id = thread_id
        self.oauth_token_refreshed = oauth_token_refreshed


def _delivered_message_id(access_token: str, gmail_message_id: str) -> str:
    """Read back the ``Message-ID`` Gmail stamped on a sent message.

    Gmail discards the ``Message-ID`` we compose and issues its own, so the id
    we'd otherwise record is one no reply can ever reference: a recipient's
    ``In-Reply-To``/``References`` carries Gmail's. Recording the delivered
    value keeps the stored id the one an inbound reply will actually name.

    Best-effort, and deliberately catching everything: the message is already
    delivered by the time this runs, and the caller above turns any exception
    into "failed to send", which would invite a retry that sends it twice. A
    dropped connection here costs the fidelity of one record instead — the
    caller falls back to the composed id.
    """
    try:
        body = _request(
            "GET",
            f"/messages/{gmail_message_id}",
            access_token,
            params={"format": "metadata", "metadataHeaders": "Message-ID"},
        )
    except Exception:
        logger.warning(
            "gmail_sent_message_id_lookup_failed", gmail_message_id=gmail_message_id
        )
        return ""
    headers = ((body.get("payload") or {}).get("headers")) or []
    for header in headers:
        if str(header.get("name") or "").lower() == "message-id":
            return str(header.get("value") or "").strip()
    return ""


class GmailEmailService:
    """Send outbound email through the inbox's Gmail account."""

    async def send_unifiedchat_email(
        self,
        inbox: UcInbox,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
    ) -> tuple[GmailSendResult, list[dict] | None]:
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        username = cfg.get("username") or ""
        if not username:
            raise GmailApiError("Inbox has no connected Gmail account")

        msg, composed_id, sent_attachments = build_outbound_message(
            from_address=cfg.get("from_address") or username,
            from_name=cfg.get("from_name") or "",
            to=to,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )

        result = await asyncio.to_thread(self._send_sync, inbox, msg, composed_id)
        logger.info(
            "gmail_email_sent",
            inbox_id=inbox.id,
            to=to,
            message_id=result.message_id,
            gmail_message_id=result.gmail_message_id,
        )
        return result, sent_attachments

    @staticmethod
    def _send_sync(inbox: UcInbox, msg, composed_id: str) -> GmailSendResult:
        """Transmit ``msg`` and resolve the delivered ``Message-ID``.

        Blocking (token refresh + two API calls); mutates ``inbox`` in memory
        when the access token is renewed, which the returned
        ``oauth_token_refreshed`` flag tells the caller to persist.
        """
        access_token, refreshed = ensure_access_token(inbox)
        raw = base64.urlsafe_b64encode(serialize_message(msg)).decode("ascii")
        body = _request("POST", "/messages/send", access_token, json={"raw": raw})

        gmail_message_id = str(body.get("id") or "")
        delivered_id = (
            _delivered_message_id(access_token, gmail_message_id)
            if gmail_message_id
            else ""
        )
        return GmailSendResult(
            delivered_id or composed_id,
            gmail_message_id=gmail_message_id,
            thread_id=str(body.get("threadId") or ""),
            oauth_token_refreshed=refreshed,
        )


__all__ = [
    "GmailApiError",
    "GmailEmailService",
    "GmailSendResult",
    "fetch_account_email",
    "fetch_new_messages",
    "has_gmail_api_config",
]
