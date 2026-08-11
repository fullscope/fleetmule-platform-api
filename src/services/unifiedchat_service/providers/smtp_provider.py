"""SMTP provider for UnifiedChat custom inboxes.

Custom carrier inboxes can configure their own outgoing SMTP server (host,
port, credentials, TLS, From address) via the inbox channel-config UI.
This module implements ``send_unifiedchat_email`` with the same surface as
``AgentMailEmailService.send_unifiedchat_email`` so ``SendEmailService`` can
swap providers without changing its call sites.

SMTP credentials are persisted encrypted on
``UcInbox.additional_attributes.channels.email`` and decrypted here only at
send time.

**Password inboxes only.** Mailboxes connected through the one-click consent
flow send through their provider's API instead (``gmail_provider`` /
``graph_provider``) — Gmail because SMTP would need the broad
``https://mail.google.com/`` scope, Outlook because a tenant can disable SMTP
AUTH mailbox-wide and silently break every send.  Gmail and Outlook accounts
set up by hand with an app password still send from here.  Message composition
is shared either way (``email_mime.build_outbound_message``); only the
transport differs.
"""

from __future__ import annotations

import asyncio
import smtplib
from email.message import EmailMessage
from typing import Any

import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    decrypt_secret,
    get_channel_config,
    resolve_email_endpoints,
)
from src.services.unifiedchat_service.providers.email_mime import build_outbound_message

logger = structlog.get_logger(__name__)


class SmtpConfigError(Exception):
    """Raised when an inbox is missing required SMTP fields."""


class SmtpSendResult:
    """Mirrors the ``message_id``/``id`` shape of AgentMail's send result.

    ``oauth_token_refreshed`` is always ``False`` here — this transport holds
    no grant to renew. It exists so every mailbox sender answers the same
    question and ``SendEmailService`` needs no branch.
    """

    def __init__(self, message_id: str, *, oauth_token_refreshed: bool = False) -> None:
        self.message_id = message_id
        self.id = message_id
        self.oauth_token_refreshed = oauth_token_refreshed


def has_smtp_config(inbox: UcInbox) -> bool:
    """Return True when the inbox has the minimum SMTP fields to send.

    Narrowly about SMTP: a mailbox on a provider API has no SMTP configuration
    and answers ``False`` here even though it can certainly send. Ask
    ``providers.sends_from_own_mailbox`` for the transport-agnostic question —
    that is the one billing and inbox resolution actually mean.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    return bool(
        endpoints.get("smtp_host")
        and endpoints.get("smtp_port")
        and cfg.get("username")
        and cfg.get("smtp_password_encrypted")
    )


def _resolve_smtp_config(inbox: UcInbox) -> dict[str, Any]:
    """Resolve endpoint + credentials for a send."""
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    endpoints = resolve_email_endpoints(cfg)
    host = endpoints.get("smtp_host")
    port = endpoints.get("smtp_port")
    username = cfg.get("username")
    password = decrypt_secret(cfg.get("smtp_password_encrypted"))

    if not (host and port and username and password):
        raise SmtpConfigError(
            "Inbox is missing required SMTP host/port/username/credentials"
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
        # Resolution can hit the OAuth token endpoint — keep it off the loop.
        cfg = await asyncio.to_thread(_resolve_smtp_config, inbox)
        msg, message_id, sent_attachments = build_outbound_message(
            from_address=cfg["from_address"],
            from_name=cfg["from_name"],
            to=to,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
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

    @classmethod
    def _send_sync(cls, cfg: dict[str, Any], msg: EmailMessage) -> None:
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
