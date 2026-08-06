"""SMTP provider for UnifiedChat custom inboxes.

Custom carrier inboxes can configure their own outgoing SMTP server (host,
port, credentials, TLS, From address) via the inbox channel-config UI.
This module implements ``send_unifiedchat_email`` with the same surface as
``AgentMailEmailService.send_unifiedchat_email`` so ``SendEmailService`` can
swap providers without changing its call sites.

SMTP credentials are persisted encrypted on
``UcInbox.additional_attributes.channels.email`` and decrypted here only at
send time.  An inbox connected through the one-click Gmail/Outlook flow
authenticates with SASL XOAUTH2 instead of a password.
"""

from __future__ import annotations

import asyncio
import base64
import smtplib
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from typing import Any

import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.email_oauth import (
    build_xoauth2_string,
    ensure_access_token,
)
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    decrypt_secret,
    get_channel_config,
    has_email_oauth,
    resolve_email_endpoints,
)

logger = structlog.get_logger(__name__)


class SmtpConfigError(Exception):
    """Raised when an inbox is missing required SMTP fields."""


class SmtpSendResult:
    """Mirrors the ``message_id``/``id`` shape of AgentMail's send result.

    ``oauth_token_refreshed`` reports that the send renewed the inbox's OAuth
    access token in memory, so the caller knows to persist the row — see
    :meth:`SmtpEmailService.send_unifiedchat_email`.
    """

    def __init__(self, message_id: str, *, oauth_token_refreshed: bool = False) -> None:
        self.message_id = message_id
        self.id = message_id
        self.oauth_token_refreshed = oauth_token_refreshed


def has_smtp_config(inbox: UcInbox) -> bool:
    """Return True when the inbox has the minimum SMTP fields to send.

    A connected OAuth mailbox satisfies the credential half without a stored
    password — the token is minted per send.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    has_credential = bool(cfg.get("smtp_password_encrypted")) or has_email_oauth(inbox)
    return bool(
        endpoints.get("smtp_host")
        and endpoints.get("smtp_port")
        and cfg.get("username")
        and has_credential
    )


def _resolve_smtp_config(inbox: UcInbox) -> dict[str, Any]:
    """Resolve endpoint + credentials for a send.

    Blocking on the OAuth path (may hit the provider's token endpoint), and
    it mutates ``inbox`` when a token is renewed — the returned
    ``oauth_refreshed`` flag rides back out on the send result so the caller
    can save the row.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    host = endpoints.get("smtp_host")
    port = endpoints.get("smtp_port")
    username = cfg.get("username")

    access_token = ""
    oauth_refreshed = False
    if has_email_oauth(inbox):
        access_token, oauth_refreshed = ensure_access_token(inbox)
        password = ""
    else:
        password = decrypt_secret(cfg.get("smtp_password_encrypted"))

    if not (host and port and username and (access_token or password)):
        raise SmtpConfigError(
            "Inbox is missing required SMTP host/port/username/credentials"
        )
    return {
        "host": host,
        "port": int(port),
        "username": username,
        "password": password,
        "access_token": access_token,
        "oauth_refreshed": oauth_refreshed,
        "use_tls": bool(cfg.get("use_tls", True)),
        "from_address": cfg.get("from_address") or username,
        "from_name": cfg.get("from_name") or "",
    }


class SmtpEmailService:
    """Send outbound email through the inbox's configured SMTP server."""

    async def send_unifiedchat_email(
        self,
        inbox: UcInbox,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
    ) -> tuple[SmtpSendResult, list[dict] | None]:
        # Resolution can hit the OAuth token endpoint — keep it off the loop.
        cfg = await asyncio.to_thread(_resolve_smtp_config, inbox)
        domain = cfg["from_address"].split("@")[-1] or "localhost"
        message_id = make_msgid(domain=domain)

        msg = EmailMessage()
        if cfg["from_name"]:
            msg["From"] = f"{cfg['from_name']} <{cfg['from_address']}>"
        else:
            msg["From"] = cfg["from_address"]
        msg["To"] = to
        msg["Subject"] = subject
        msg["Date"] = formatdate(localtime=True)
        msg["Message-ID"] = message_id
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
            msg["References"] = in_reply_to

        msg.set_content("This message is best viewed in HTML.")
        msg.add_alternative(body_html or "", subtype="html")

        sent_attachments: list[dict] | None = None
        if attachments:
            sent_attachments = []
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

        await asyncio.to_thread(self._send_sync, cfg, msg)

        logger.info(
            "smtp_email_sent",
            inbox_id=inbox.id,
            host=cfg["host"],
            to=to,
            message_id=message_id,
        )
        return (
            SmtpSendResult(
                message_id, oauth_token_refreshed=bool(cfg["oauth_refreshed"])
            ),
            sent_attachments,
        )

    @staticmethod
    def _authenticate(smtp: smtplib.SMTP, cfg: dict[str, Any]) -> None:
        """Log in with XOAUTH2 when the inbox is OAuth-connected, else password.

        ``SMTP.login`` runs its own EHLO; ``SMTP.auth`` does not, and it reads
        the mechanism list EHLO populates — so the OAuth branch has to greet
        the server itself first.
        """
        if cfg["access_token"]:
            smtp.ehlo()
            # smtplib base64-encodes the authobject's return value itself.
            initial_response = build_xoauth2_string(
                cfg["username"], cfg["access_token"]
            )
            smtp.auth("XOAUTH2", lambda challenge=None: initial_response)
            return
        smtp.login(cfg["username"], cfg["password"])

    @classmethod
    def _send_sync(cls, cfg: dict[str, Any], msg: EmailMessage) -> None:
        host = cfg["host"]
        port = cfg["port"]
        # Port 465 is implicit TLS; everything else uses STARTTLS when use_tls.
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=130) as smtp:
                cls._authenticate(smtp, cfg)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=130) as smtp:
                if cfg["use_tls"]:
                    smtp.starttls()
                cls._authenticate(smtp, cfg)
                smtp.send_message(msg)


__all__ = [
    "SmtpConfigError",
    "SmtpEmailService",
    "SmtpSendResult",
    "has_smtp_config",
]
