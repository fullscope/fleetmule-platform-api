"""Resend provider for UnifiedChat.

Scoped to UnifiedChat needs only: send a message from a Resend-verified
sender address (the ``UcInbox.email``) via the Resend SDK. Uses
``settings.unifiedchat.resend.api_key``, which is distinct from the shared
transactional ``settings.resend.api_key``.

Mirrors the ``send_unifiedchat_email`` surface of
:class:`AgentMailEmailService` / :class:`SmtpEmailService` so
``SendEmailService`` can swap providers without changing its call sites.
Where AgentMail addresses an inbox by ``mailbox_id``, Resend addresses by
the ``from`` sender address, so this method takes ``from_email`` instead.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
from email.utils import formataddr

import resend
import structlog

from src.settings import get_settings

logger = structlog.get_logger()


def _parse_resend_expiry(value: str | None) -> datetime:
    """Parse a Resend ISO-8601 expiry into an aware ``datetime``.

    Falls back to a conservative ~55 min from now when the value is missing or
    unparseable (Resend presigned attachment URLs are valid for ~1 hour).
    """
    if value:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (ValueError, TypeError):
            pass
    return datetime.now(UTC) + timedelta(minutes=55)


class ResendSendResult:
    """Mirrors the ``message_id``/``id`` shape of AgentMail's send result."""

    def __init__(self, message_id: str) -> None:
        self.message_id = message_id
        self.id = message_id


class ResendReceivedAttachment:
    """Presigned download details for an inbound attachment.

    Mirrors the ``download_url`` / ``expires_at`` (aware ``datetime``) surface
    of AgentMail's ``get_attachment`` result so the shared attachment proxy can
    consume either provider without branching on shape.
    """

    def __init__(self, download_url: str, expires_at: datetime) -> None:
        self.download_url = download_url
        self.expires_at = expires_at


class ResendEmailService:
    _enabled: bool

    def __init__(self) -> None:
        # Read settings at instantiation time (not import time) so tests can
        # toggle DEBUG_MOCK_EMAIL_SERVICE via env vars + cache_clear() before
        # constructing the service.
        settings = get_settings()
        if settings.DEBUG_MOCK_EMAIL_SERVICE:
            self._enabled = False
            logger.warning("debug_skipped_unifiedchat_resend_client_init_by_mock")
        else:
            self._enabled = True
            resend.api_key = settings.unifiedchat.resend.api_key.get_secret_value()

    async def send_unifiedchat_email(
        self,
        from_email: str,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
        from_name: str | None = None,
        body_text: str | None = None,
    ) -> tuple[ResendSendResult, list[dict] | None]:
        """Send a UnifiedChat email via Resend.

        Sends from ``from_email`` (must be on a Resend-verified domain) and
        supports RFC-2822 threading via ``in_reply_to``. ``from_name``, when
        given, is the display name put in front of that address, and
        ``body_text`` the plain-text part sent alongside the HTML. Resend does
        not return per-attachment IDs on send, so the second tuple element is
        always ``None`` — :class:`SendEmailService` falls back to building
        attachment metadata from the input payload.
        """
        assert self._enabled, (
            "Resend client disabled — send_unifiedchat_email must not be called in mock mode"
        )

        params: dict = {
            "from": formataddr((from_name, from_email)) if from_name else from_email,
            "to": to,
            "subject": subject,
            "html": body_html,
        }
        if body_text:
            params["text"] = body_text
        if in_reply_to:
            params["headers"] = {
                "In-Reply-To": in_reply_to,
                "References": in_reply_to,
            }
        if attachments:
            params["attachments"] = [
                {
                    "filename": a.get("filename", "attachment"),
                    # The shared payload base64-encodes bytes for AgentMail
                    # parity; Resend wants the raw byte sequence as a list.
                    "content": list(
                        base64.b64decode(a["content"])
                        if isinstance(a.get("content"), str)
                        else a.get("content", b"")
                    ),
                    "content_type": a.get("content_type", "application/octet-stream"),
                }
                for a in attachments
            ]

        response = resend.Emails.send(params)
        message_id = response.get("id", "") if isinstance(response, dict) else ""
        logger.info(
            "resend_sent",
            from_email=from_email,
            from_name=from_name,
            to=to,
            message_id=message_id,
        )
        return ResendSendResult(message_id), None

    def fetch_received_email(self, email_id: str) -> dict | None:
        """Fetch a received (inbound) email's full content from Resend.

        Resend's ``email.received`` webhook carries only metadata — the body,
        headers and attachment list must be retrieved from the Receiving API
        (``GET /emails/receiving/{id}``). Returns the ``ReceivedEmail`` mapping
        (``html``, ``text``, ``headers``, ``from``, ``to``, ``cc``,
        ``subject``, ``message_id``, ``attachments`` metadata) or ``None`` in
        mock mode so inbound processing degrades gracefully in tests.
        """
        if not self._enabled:
            logger.warning("debug_skipped_resend_fetch_received_email_by_mock")
            return None
        email = resend.Emails.Receiving.get(email_id=email_id)
        return dict(email) if email is not None else None

    def get_received_attachment(
        self, email_id: str, attachment_id: str
    ) -> ResendReceivedAttachment:
        """Resolve a presigned download URL for an inbound attachment.

        Calls ``GET /emails/receiving/{id}/attachments/{attachment_id}`` and
        returns the URL plus its parsed expiry. The presigned URL is valid for
        ~1 hour, so callers should cache it and re-resolve on expiry.
        """
        assert self._enabled, (
            "Resend client disabled — get_received_attachment must not be called in mock mode"
        )
        details = resend.Emails.Receiving.Attachments.get(
            email_id=email_id, attachment_id=attachment_id
        )
        details = dict(details) if details is not None else {}
        return ResendReceivedAttachment(
            download_url=details.get("download_url", ""),
            expires_at=_parse_resend_expiry(details.get("expires_at")),
        )


__all__ = [
    "ResendEmailService",
    "ResendReceivedAttachment",
    "ResendSendResult",
]
