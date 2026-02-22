import time

import resend
import structlog

from src.db.models.driver import Driver
from src.settings.settings import get_settings

logger = structlog.get_logger()
settings = get_settings()


class EmailService:
    def __init__(self):
        resend.api_key = settings.RESEND_API_KEY

    def _send_email_raw(self, to: str, subject: str, html: str, from_email: str):
        """Universal raw email sender with logging."""
        logger.debug(
            "email_sending_start",
            to=to,
            subject=subject,
            from_email=from_email,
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
            response = resend.Emails.send(
                {
                    "from": from_email,
                    "to": to,
                    "subject": subject,
                    "html": html,
                }
            )
            logger.debug(
                "email_sending_success",
                to=to,
                subject=subject,
                resend_id=response.get("id"),
            )
            return response
        except Exception as e:
            logger.error(
                "email_sending_failed",
                to=to,
                subject=subject,
                error=str(e),
            )
            raise

    def send_application_link(self, driver: Driver, client_name: str):
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        html = f"<p>Hello {driver.first_name},</p><p>{client_name} invites you to apply. Click <a href='{link}'>here</a>.</p>"
        return self._send_email_raw(
            to=driver.email,
            subject=f"Invitation to apply at {client_name}",
            html=html,
            from_email="onboarding@fleetmule.com",
        )

    def send_application_reminder(self, driver: Driver, client_name: str):
        link = f"{settings.FRONTEND_BASE_URL}/apply/{driver.application_token}"
        html = f"<p>Hello {driver.first_name},</p><p>This is a reminder to complete your application for {client_name}. Click <a href='{link}'>here</a>.</p>"
        return self._send_email_raw(
            to=driver.email,
            subject=f"Reminder: Complete your application for {client_name}",
            html=html,
            from_email="onboarding@fleetmule.com",
        )

    def send_consent_request(self, driver: Driver, consent_url: str):
        html = f"<p>Hello {driver.first_name},</p><p>Please review and sign the required consent forms <a href='{consent_url}'>here</a>.</p>"
        return self._send_email_raw(
            to=driver.email,
            subject="Action Required: Consent Forms",
            html=html,
            from_email="compliance@fleetmule.com",
        )

    def send_esign_request(
        self,
        signer_name: str,
        signer_email: str,
        agreement_title: str,
        signing_url: str,
    ):
        html = f"<p>Hello {signer_name},</p><p>Please review and sign the required document: <b>{agreement_title}</b>.</p><p>Click <a href='{signing_url}'>here</a> to securely view and sign this document.</p>"
        return self._send_email_raw(
            to=signer_email,
            subject=f"Signature Requested: {agreement_title}",
            html=html,
            # TODO: hard-coded: from email value
            from_email="esign@fleetmule.com",
        )


_email_service_instance = None


def get_email_service() -> EmailService:
    global _email_service_instance
    if _email_service_instance is None:
        _email_service_instance = EmailService()
    return _email_service_instance
