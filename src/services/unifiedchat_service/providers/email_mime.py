"""RFC 822 parsing and composition shared by the mailbox transports.

Three providers move real mail for custom carrier inboxes — IMAP/SMTP (any
server, password or Microsoft XOAUTH2) and the Gmail REST API — and all of
them deal in the same RFC 822 bytes at the edges. This module owns that
common half so neither transport has to import from the other:

* inbound — :func:`parse_inbound_message` maps a parsed :class:`Message` into
  the canonical payload ``IncomingEmailService`` consumes, uploading
  attachments to S3 on the way (neither IMAP nor Gmail keeps a durable remote
  store the attachment proxy could fetch from later, unlike AgentMail).
* outbound — :func:`build_outbound_message` composes the multipart message
  both senders transmit, one over SMTP and one as a base64url blob.

Everything here is transport-agnostic: no sockets, no tokens, no provider
SDKs.
"""

from __future__ import annotations

import base64
import uuid
from email.header import decode_header, make_header
from email.message import EmailMessage, Message
from email.utils import formatdate, getaddresses, make_msgid, parseaddr

import structlog
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.uc_inbox import UcInbox

from src.utils.filename import sanitize_filename
from src.utils.filenames import storage_headers

logger = structlog.get_logger(__name__)


def decode_header_value(value: str | None) -> str:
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


def body_parts(msg: Message) -> tuple[str, str]:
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


def extract_attachments(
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
        filename = sanitize_filename(decode_header_value(raw_filename) or "attachment")
        mime = part.get_content_type() or "application/octet-stream"
        attachment_id = uuid.uuid4().hex
        s3_key = (
            f"clients/{carrier_id}/unifiedchat/inbox/{inbox_id}"
            f"/attachments/{attachment_id}/{filename}"
        )
        # Inbound email attachments are third-party content: markup is stored
        # inert so no URL for it can render (see ``storage_headers``).
        storage_type, storage_disposition = storage_headers(mime)
        if not get_s3_service().upload_file(
            content, s3_key, storage_type, content_disposition=storage_disposition
        ):
            logger.error(
                "email_attachment_upload_failed", inbox_id=inbox_id, s3_key=s3_key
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


def parse_inbound_message(
    msg: Message, *, inbox: UcInbox, provider: str, thread_id: str = ""
) -> dict:
    """Map a parsed email into the canonical inbound payload shape.

    ``thread_id`` is the transport's own conversation identifier where it has
    one. IMAP has no such concept and passes ``""``; the Gmail API returns a
    real ``threadId`` that groups a reply with the message it answers.
    """
    from_address = parseaddr(msg.get("From"))[1]
    to_addresses = [a for _, a in getaddresses(msg.get_all("To") or []) if a]
    cc_addresses = [a for _, a in getaddresses(msg.get_all("Cc") or []) if a]
    body_text, body_html = body_parts(msg)
    attachments = extract_attachments(
        msg, carrier_id=inbox.carrier_id, inbox_id=inbox.id
    )
    return {
        "provider": provider,
        "inbox_id": "",
        "from_address": from_address,
        "to_addresses": to_addresses,
        "cc_addresses": cc_addresses,
        "message_id": (msg.get("Message-ID") or "").strip(),
        "thread_id": thread_id,
        "subject": decode_header_value(msg.get("Subject")),
        "body_text": body_text,
        "body_html": body_html,
        "body_url": "",
        "preview": "",
        "in_reply_to": (msg.get("In-Reply-To") or "").strip() or None,
        "references": (msg.get("References") or "").split(),
        "attachments": attachments,
    }


def build_outbound_message(
    *,
    from_address: str,
    from_name: str,
    to: str,
    subject: str,
    body_html: str,
    attachments: list[dict] | None = None,
    in_reply_to: str | None = None,
) -> tuple[EmailMessage, str, list[dict] | None]:
    """Compose an outbound message.

    Returns ``(message, message_id, sent_attachments)``.  ``message_id`` is the
    RFC 822 ``Message-ID`` stamped on the message; note that both Gmail
    transports replace it in flight, so a caller that needs the delivered value
    has to read it back from the provider rather than trusting this one.

    ``sent_attachments`` is ``None`` when the caller passed no attachments,
    mirroring the AgentMail sender's contract.
    """
    domain = from_address.split("@")[-1] or "localhost"
    message_id = make_msgid(domain=domain)

    msg = EmailMessage()
    msg["From"] = f"{from_name} <{from_address}>" if from_name else from_address
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to

    msg.set_content("This message is best viewed in HTML.")
    msg.add_alternative(body_html or "", subtype="html")

    if not attachments:
        return msg, message_id, None

    sent_attachments: list[dict] = []
    for a in attachments:
        content = a.get("content", b"")
        if isinstance(content, str):
            # Caller already base64-encoded for AgentMail parity.
            content = base64.b64decode(content)
        filename = a.get("filename", "attachment")
        content_type = a.get("content_type", "application/octet-stream")
        maintype, _, subtype = content_type.partition("/")
        msg.add_attachment(
            content,
            maintype=maintype or "application",
            subtype=subtype or "octet-stream",
            filename=filename,
        )
        sent_attachments.append(
            {
                "filename": filename,
                "content_type": content_type,
                "size": len(content),
            }
        )
    return msg, message_id, sent_attachments


def serialize_message(msg: EmailMessage) -> bytes:
    """Flatten ``msg`` to RFC 822 bytes with CRLF line endings.

    ``EmailMessage.as_bytes()`` uses the policy's ``linesep``, which is ``\\n``
    — not the CRLF the wire format is defined in. Two things in a composed
    message are terminator-sensitive and silently wrong without it:

    * a quoted-printable **soft line break** is ``=`` followed by CRLF, and the
      HTML part is always quoted-printable (its lines run past the 78-column
      limit). A parser that doesn't recognise the break leaves the ``=`` in the
      text and folds the newline into whitespace, so the body arrives sprayed
      with stray ``=`` mid-word and mid-tag.
    * a **folded header** continues on a line starting with whitespace after
      CRLF; unfolded by the same rule, a long ``Subject`` breaks apart instead.

    ``smtplib.send_message`` re-flattens with CRLF on its own, so the SMTP
    transport never saw this; the two API transports hand over the bytes
    themselves and must ask for it. Gmail normalises bare LF, but Exchange does
    not — Outlook recipients got the mangled copy.
    """
    return msg.as_bytes(policy=msg.policy.clone(linesep="\r\n"))


__all__ = [
    "body_parts",
    "build_outbound_message",
    "decode_header_value",
    "extract_attachments",
    "parse_inbound_message",
    "serialize_message",
]
