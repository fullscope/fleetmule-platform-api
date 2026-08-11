"""IMAP provider for UnifiedChat custom inboxes.

Carrier inboxes configured with a username and password read incoming mail
directly from their own IMAP server instead of relying on email forwarding.
The beat task ``poll_imap_inboxes`` calls :func:`fetch_new_emails` on a fixed
cadence; new messages are parsed into the canonical inbound payload that
:class:`IncomingEmailService` already consumes.

Credentials are the same ones used for SMTP, stored encrypted on
``UcInbox.additional_attributes.channels.email`` and decrypted here only at
fetch time.

**Password inboxes only.** Mailboxes connected through the one-click consent
flow never reach this module: neither provider's OAuth grant can drive IMAP.
Google's would need the broad ``https://mail.google.com/`` scope, and
Microsoft's Exchange scopes are subject to a tenant-level SMTP AUTH switch, so
both are read through their provider's API instead (``gmail_provider`` /
``graph_provider``). Gmail and Outlook accounts set up by hand with an app
password still come through here — that path involves no OAuth grant at all.
"""

from __future__ import annotations

import email
import imaplib

import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    describe_email_transport,
    get_channel_config,
    get_email_imap_uid,
    get_email_password,
    resolve_email_endpoints,
    set_email_imap_uid,
)
from src.services.unifiedchat_service.providers.email_mime import parse_inbound_message

logger = structlog.get_logger(__name__)

# Cap a single poll so one busy mailbox can't monopolise the worker.
_MAX_MESSAGES_PER_POLL = 50

# Default IMAPS port when a custom config omits one.
_DEFAULT_IMAP_PORT = 993

# Socket timeout (seconds) for the IMAP connection. Without it the connect and
# subsequent calls fall back to an infinite socket timeout; a hung connection
# would permanently tie up the ``asyncio.to_thread`` worker this runs on.
_IMAP_TIMEOUT_SECONDS = 30


def has_imap_config(inbox: UcInbox) -> bool:
    """Return True when the inbox has the minimum IMAP fields to poll.

    Narrowly about IMAP: a mailbox on a provider API has no IMAP configuration
    and answers ``False`` here even though it is perfectly pollable. Ask
    ``providers.has_incoming_email_config`` for the transport-agnostic question.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    return bool(
        endpoints.get("imap_host")
        and cfg.get("username")
        and cfg.get("smtp_password_encrypted")
    )


def fetch_new_emails(inbox: UcInbox) -> list[dict]:
    """Return canonical payloads for messages newer than the inbox watermark.

    Blocking (uses :mod:`imaplib` and synchronous S3 uploads) — call via
    ``asyncio.to_thread``.  On the very first poll this establishes a
    watermark at the newest message (mutating the in-memory ``inbox`` so the
    caller can persist it) and returns ``[]`` rather than ingesting the
    carrier's entire mailbox history.  Each returned payload carries an
    ``imap_uid`` the caller advances the watermark to after processing.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    host = endpoints.get("imap_host")
    port = int(endpoints.get("imap_port") or _DEFAULT_IMAP_PORT)
    username = cfg.get("username")
    password = get_email_password(inbox)
    if not (host and username and password):
        return []

    last_uid = get_email_imap_uid(inbox)
    payloads: list[dict] = []

    conn = imaplib.IMAP4_SSL(host, port, timeout=_IMAP_TIMEOUT_SECONDS)
    try:
        try:
            conn.login(username, password)
        except imaplib.IMAP4.error as exc:
            # The server's rejection text ("Invalid credentials", "AUTHENTICATE
            # failed") doesn't name the mailbox provider, so record which one
            # refused us — a stale app password and a wrong custom host look
            # identical in the log otherwise.
            logger.warning(
                "imap_auth_failed",
                inbox_id=inbox.id,
                error=str(exc),
                **describe_email_transport(inbox),
            )
            raise
        conn.select("INBOX")

        if last_uid <= 0:
            # First poll: watermark at the newest message; ingest nothing
            # historical.
            typ, data = conn.uid("search", None, "ALL")
            uids = data[0].split() if typ == "OK" and data and data[0] else []
            baseline = int(uids[-1]) if uids else 0
            set_email_imap_uid(inbox, baseline)
            return []

        typ, data = conn.uid("search", None, f"UID {last_uid + 1}:*")
        if typ != "OK" or not data or not data[0]:
            return []
        # IMAP's ``n:*`` always returns the last message even when its UID is
        # below ``n``; filter to genuinely-new UIDs and bound the batch.
        new_uids = sorted(u for u in (int(x) for x in data[0].split()) if u > last_uid)
        new_uids = new_uids[:_MAX_MESSAGES_PER_POLL]

        for uid in new_uids:
            typ, msg_data = conn.uid("fetch", str(uid), "(RFC822)")
            if typ != "OK" or not msg_data or not msg_data[0]:
                continue
            raw = msg_data[0][1]
            if not isinstance(raw, (bytes, bytearray)):
                continue
            payload = parse_inbound_message(
                email.message_from_bytes(raw), inbox=inbox, provider="imap"
            )
            payload["imap_uid"] = uid
            payloads.append(payload)
    finally:
        try:
            conn.logout()
        except Exception:
            pass
    return payloads


__all__ = ["fetch_new_emails", "has_imap_config"]
