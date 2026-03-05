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

    def _send_raw(
        self,
        to: str,
        subject: str,
        html: str,
        from_email: str,
        attachments: list[dict] | None = None,
    ) -> dict:
        params: dict = {
            "from": from_email,
            "to": to,
            "subject": subject,
            "html": html,
        }
        if attachments:
            params["attachments"] = [
                {"filename": a["filename"], "content": list(a["content"])}
                for a in attachments
            ]
        response = resend.Emails.send(params)
        return response
