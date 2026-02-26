"""Base email service — provider-agnostic interface + shared domain helpers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import structlog

from src.db.models.driver import Driver
from src.settings.settings import get_settings
from src.settings.third_party import EmailInboxes

logger = structlog.get_logger()
settings = get_settings()


class BaseEmailService(ABC):
    """Provider-agnostic email service with shared domain helpers."""

    def __init__(self, provider_inboxes: EmailInboxes) -> None:
        self._provider_inboxes = provider_inboxes
        self._ensure_inboxes()

    # ------------------------------------------------------------------
    # Inbox resolution
    # ------------------------------------------------------------------
    def get_inbox(self, name: str = "default") -> str:
        """Resolve an inbox name to an email address.

        Resolution order:
        1. Provider-specific inbox
        2. Global default inbox with the same name
        3. Fall back to ``"default"`` inbox
        4. Hardcoded last-resort address
        """
        # 1. Provider-specific
        val = self._provider_inboxes.get(name)
        if val:
            return val
        # 2. Global default with same name
        val = settings.email_inboxes.get(name)
        if val:
            return val
        # 3. Fall back to "default" (guard against infinite recursion)
        if name != "default":
            return self.get_inbox("default")
        # 4. Hardcoded last resort
        return "notifications@fleetmule.com"

    # ------------------------------------------------------------------
    # Abstract – each provider implements only this
    # ------------------------------------------------------------------
    @abstractmethod
    def _send_raw(self, to: str, subject: str, html: str, from_email: str) -> dict:
        """Send a raw email through the concrete provider.

        Returns a dict that must contain at least ``{"id": "<message-id>"}``.
        """

    # ------------------------------------------------------------------
    # Hook for providers that support inbox auto-creation
    # ------------------------------------------------------------------
    def _ensure_inboxes(self) -> None:  # noqa: B027
        """Override in providers that support inbox auto-creation."""

    # ------------------------------------------------------------------
    # Shared entry-point (mock-mode + logging live here)
    # ------------------------------------------------------------------
    def _send_email_raw(
        self, to: str, subject: str, html: str, from_email: str
    ) -> dict | bool:
        logger.debug(
            "email_sending_start",
            to=to,
            subject=subject,
            from_email=from_email,
            provider=self.__class__.__name__,
            html_preview=html[:100] + "..." if len(html) > 100 else html,
        )
        try:
            if settings.DEBUG_MOCK_EMAIL_SERVICE:
                logger.warn(
                    "debug_skipped_email_sending_success_by_mock",
                    to=to,
                    subject=subject,
                    resend_id="mock_id",
                    html_preview=html,
                )
                time.sleep(2)
                return True

            response = self._send_raw(to, subject, html, from_email)
            logger.debug(
                "email_sending_success",
                to=to,
                subject=subject,
                provider=self.__class__.__name__,
                message_id=response.get("id"),
            )
            return response
        except Exception as e:
            logger.error(
                "email_sending_failed",
                to=to,
                subject=subject,
                provider=self.__class__.__name__,
                error=str(e),
            )
            raise

    # ------------------------------------------------------------------
    # Domain helpers (shared across all providers)
    # ------------------------------------------------------------------
    def send_application_link(self, driver: Driver, client_name: str):
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        html = (
            f"<p>Hello {driver.first_name},</p>"
            f"<p>{client_name} invites you to apply. "
            f"Click <a href='{link}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject=f"Invitation to apply at {client_name}",
            html=html,
            from_email=self.get_inbox("default"),
        )

    def send_application_reminder(self, driver: Driver, client_name: str):
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        html = (
            f"<p>Hello {driver.first_name},</p>"
            f"<p>This is a reminder to complete your application for {client_name}. "
            f"Click <a href='{link}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject=f"Reminder: Complete your application for {client_name}",
            html=html,
            from_email=self.get_inbox("default"),
        )

    def send_consent_request(self, driver: Driver, consent_url: str):
        html = (
            f"<p>Hello {driver.first_name},</p>"
            f"<p>Please review and sign the required consent forms "
            f"<a href='{consent_url}'>here</a>.</p>"
        )
        return self._send_email_raw(
            to=driver.email,
            subject="Action Required: Consent Forms",
            html=html,
            from_email=self.get_inbox("default"),
        )

    def send_esign_request(
        self,
        signer_name: str,
        signer_email: str,
        agreement_title: str,
        signing_url: str,
    ):
        html = (
            f"<p>Hello {signer_name},</p>"
            f"<p>Please review and sign the required document: "
            f"<b>{agreement_title}</b>.</p>"
            f"<p>Click <a href='{signing_url}'>here</a> to securely view "
            f"and sign this document.</p>"
        )
        return self._send_email_raw(
            to=signer_email,
            subject=f"Signature Requested: {agreement_title}",
            html=html,
            from_email=self.get_inbox("default"),
        )
