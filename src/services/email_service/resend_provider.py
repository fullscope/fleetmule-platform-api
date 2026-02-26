"""Resend email provider."""

from __future__ import annotations

import resend

from src.services.email_service.base import BaseEmailService
from src.settings.settings import get_settings

settings = get_settings()


class ResendEmailService(BaseEmailService):
    def __init__(self) -> None:
        resend.api_key = settings.resend.api_key
        super().__init__(provider_inboxes=settings.resend.inboxes)

    def _send_raw(self, to: str, subject: str, html: str, from_email: str) -> dict:
        response = resend.Emails.send(
            {
                "from": from_email,
                "to": to,
                "subject": subject,
                "html": html,
            }
        )
        return response
