"""SMTP provider for UnifiedChat custom inboxes.

Custom carrier inboxes can configure their own outgoing SMTP server (host,
port, credentials, TLS, From address) via the inbox channel-config UI.
This module implements ``send_unifiedchat_email`` with the same surface as
``AgentMailEmailService.send_unifiedchat_email`` so ``SendEmailService`` can
swap providers without changing its call sites.

SMTP credentials are persisted encrypted on
``UcInbox.additional_attributes.channels.email`` and decrypted here only at
send time.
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

from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    decrypt_secret,
    get_channel_config,
    resolve_email_endpoints,
)

logger = structlog.get_logger(__name__)


class SmtpConfigError(Exception):
    """Raised when an inbox is missing required SMTP fields."""


class SmtpSendResult:
    """Mirrors the ``message_id``/``id`` shape of AgentMail's send result."""

    def __init__(self, message_id: str) -> None:
        self.message_id = message_id
        self.id = message_id


def has_smtp_config(inbox: UcInbox) -> bool:
    """Return True when the inbox has the minimum SMTP fields to send."""
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    return bool(
        endpoints.get("smtp_host")
        and endpoints.get("smtp_port")
        and cfg.get("username")
        and cfg.get("smtp_password_encrypted")
    )


def _resolve_smtp_config(inbox: UcInbox) -> dict[str, Any]:
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    host = endpoints.get("smtp_host")
    port = endpoints.get("smtp_port")
    username = cfg.get("username")
    password = decrypt_secret(cfg.get("smtp_password_encrypted"))
    if not (host and port and username and password):
        raise SmtpConfigError(
            "Inbox is missing required SMTP host/port/username/password"
        )
    return {
        "host": host,
        "port": int(port),
        "username": username,
        "password": password,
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
        cfg = _resolve_smtp_config(inbox)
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
        return SmtpSendResult(message_id), sent_attachments

    @staticmethod
    def _send_sync(cfg: dict[str, Any], msg: EmailMessage) -> None:
        host = cfg["host"]
        port = cfg["port"]
        # Port 465 is implicit TLS; everything else uses STARTTLS when use_tls.
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=130) as smtp:
                smtp.login(cfg["username"], cfg["password"])
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=130) as smtp:
                if cfg["use_tls"]:
                    smtp.starttls()
                smtp.login(cfg["username"], cfg["password"])
                smtp.send_message(msg)


__all__ = [
    "SmtpConfigError",
    "SmtpEmailService",
    "SmtpSendResult",
    "has_smtp_config",
]
