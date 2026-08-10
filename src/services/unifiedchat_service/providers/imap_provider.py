"""IMAP provider for UnifiedChat custom inboxes.

Custom carrier inboxes read incoming mail directly from their own IMAP
server (Gmail / Outlook / custom) instead of relying on email forwarding.
The beat task ``poll_imap_inboxes`` calls :func:`fetch_new_emails` on a
fixed cadence; new messages are parsed into the canonical inbound payload
that :class:`IncomingEmailService` already consumes.

Attachments are persisted to S3 at fetch time: IMAP has no durable remote
store the attachment proxy could fetch from later (unlike AgentMail /
Resend), so each part's bytes are uploaded immediately and the resulting
``s3_key`` is recorded on the message's attachment metadata.

Credentials are the same ones used for SMTP, stored encrypted on
``UcInbox.additional_attributes.channels.email`` and decrypted here only at
fetch time.  An inbox connected through the one-click Gmail/Outlook flow
authenticates with SASL XOAUTH2 instead of a password; everything after the
login handshake is identical.
"""

from __future__ import annotations

import email
import imaplib
import uuid
from email.header import decode_header, make_header
from email.message import Message
from email.utils import getaddresses, parseaddr

import structlog
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.email_oauth import (
    build_xoauth2_string,
    ensure_access_token,
)
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    describe_email_transport,
    get_channel_config,
    get_email_imap_uid,
    get_email_password,
    has_email_oauth,
    resolve_email_endpoints,
    set_email_imap_uid,
)
from src.utils.filename import sanitize_filename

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

    A connected OAuth mailbox satisfies the credential half without a stored
    password — the token is minted per fetch.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    has_credential = bool(cfg.get("smtp_password_encrypted")) or has_email_oauth(inbox)
    return bool(endpoints.get("imap_host") and cfg.get("username") and has_credential)


def _decode_header(value: str | None) -> str:
    """Decode an RFC 2047 encoded header into a plain string."""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def _part_text(part: Message) -> str:
    try:
        payload = part.get_payload(decode=True)
        if payload is None:
            return ""
        charset = part.get_content_charset() or "utf-8"
        return payload.decode(charset, errors="replace")
    except Exception:
        return ""


def _body_parts(msg: Message) -> tuple[str, str]:
    """Return ``(text, html)`` bodies from a parsed message."""
    text = ""
    html = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disposition = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            ctype = part.get_content_type()
            if ctype == "text/plain" and not text:
                text = _part_text(part)
            elif ctype == "text/html" and not html:
                html = _part_text(part)
    elif msg.get_content_type() == "text/html":
        html = _part_text(msg)
    else:
        text = _part_text(msg)
    return text, html


def _extract_attachments(
    msg: Message, *, carrier_id: int | None, inbox_id: int
) -> list[dict]:
    """Upload each attachment part to S3 and return its metadata.

    Parts that fail to upload are skipped (logged) rather than aborting the
    whole message — a single bad attachment must not block ingesting the
    email body.
    """
    out: list[dict] = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = str(part.get("Content-Disposition") or "").lower()
        raw_filename = part.get_filename()
        if "attachment" not in disposition and not raw_filename:
            continue
        content = part.get_payload(decode=True)
        if not content:
            continue
        filename = sanitize_filename(_decode_header(raw_filename) or "attachment")
        mime = part.get_content_type() or "application/octet-stream"
        attachment_id = uuid.uuid4().hex
        s3_key = (
            f"clients/{carrier_id}/unifiedchat/inbox/{inbox_id}"
            f"/attachments/{attachment_id}/{filename}"
        )
        if not get_s3_service().upload_file(content, s3_key, mime):
            logger.error(
                "imap_attachment_upload_failed", inbox_id=inbox_id, s3_key=s3_key
            )
            continue
        out.append(
            {
                "attachment_id": attachment_id,
                "s3_key": s3_key,
                "filename": filename,
                "content_type": mime,
                "size": len(content),
            }
        )
    return out


def _parse_message(msg: Message, *, inbox: UcInbox) -> dict:
    """Map a parsed email into the canonical inbound payload shape."""
    from_address = parseaddr(msg.get("From"))[1]
    to_addresses = [a for _, a in getaddresses(msg.get_all("To") or []) if a]
    cc_addresses = [a for _, a in getaddresses(msg.get_all("Cc") or []) if a]
    body_text, body_html = _body_parts(msg)
    attachments = _extract_attachments(
        msg, carrier_id=inbox.carrier_id, inbox_id=inbox.id
    )
    return {
        "provider": "imap",
        "inbox_id": "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        "message_id": (msg.get("Message-ID") or "").strip(),
        "thread_id": "",
        "subject": _decode_header(msg.get("Subject")),
        "body_text": body_text,
        "body_html": body_html,
        "body_url": "",
        "preview": "",
        "in_reply_to": (msg.get("In-Reply-To") or "").strip() or None,
        "attachments": attachments,
    }


def fetch_new_emails(inbox: UcInbox) -> list[dict]:
    """Return canonical payloads for messages newer than the inbox watermark.

    Blocking (uses :mod:`imaplib` and synchronous S3 uploads) — call via
    ``asyncio.to_thread``.  On the very first poll this establishes a
    watermark at the newest message (mutating the in-memory ``inbox`` so the
    caller can persist it) and returns ``[]`` rather than ingesting the
    carrier's entire mailbox history.  Each returned payload carries an
    ``imap_uid`` the caller advances the watermark to after processing.

    An OAuth-connected inbox may also have its access token renewed here,
    which is written to the same in-memory row — the caller's post-fetch save
    covers both mutations.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    host = endpoints.get("imap_host")
    port = int(endpoints.get("imap_port") or _DEFAULT_IMAP_PORT)
    username = cfg.get("username")
    use_oauth = has_email_oauth(inbox)
    # Minted before the socket opens so a refresh failure surfaces as a plain
    # config error instead of a half-open IMAP connection.
    access_token = ensure_access_token(inbox)[0] if use_oauth else ""
    password = "" if use_oauth else get_email_password(inbox)
    if not (host and username and (access_token or password)):
        return []

    last_uid = get_email_imap_uid(inbox)
    payloads: list[dict] = []

    conn = imaplib.IMAP4_SSL(host, port, timeout=_IMAP_TIMEOUT_SECONDS)
    try:
        try:
            if use_oauth:
                # imaplib base64-encodes whatever the authobject returns.
                auth_string = build_xoauth2_string(username, access_token)
                conn.authenticate("XOAUTH2", lambda _challenge: auth_string.encode())
            else:
                conn.login(username, password)
        except imaplib.IMAP4.error as exc:
            # The server's rejection text ("Invalid credentials", "AUTHENTICATE
            # failed") doesn't name the mailbox provider, so record which one
            # refused us — Gmail, Outlook and custom servers each fail for
            # different reasons (revoked grant vs. app password vs. bad host).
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
            payload = _parse_message(email.message_from_bytes(raw), inbox=inbox)
            payload["imap_uid"] = uid
            payloads.append(payload)
    finally:
        try:
            conn.logout()
        except Exception:
            pass
    return payloads


__all__ = ["fetch_new_emails", "has_imap_config"]
