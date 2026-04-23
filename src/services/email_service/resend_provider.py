"""Resend email provider."""

from __future__ import annotations

import resend
import structlog

from src.services.email_service.base import BaseEmailService
from src.settings import get_settings

logger = structlog.get_logger()


class ResendEmailService(BaseEmailService):
    def __init__(self) -> None:
        # Read settings at instantiation time (not import time) so tests can
        # toggle DEBUG_MOCK_EMAIL_SERVICE via env vars + cache_clear() before
        # constructing the service.
        settings = get_settings()
        if settings.DEBUG_MOCK_EMAIL_SERVICE:
            logger.warning("debug_skipped_resend_client_init_by_mock")
        else:
            resend.api_key = settings.resend.api_key.get_secret_value()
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
