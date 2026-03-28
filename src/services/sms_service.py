"""
SMS Service using Twilio
Handles sending application and hiring pipeline SMS messages.
Ported from old-fleetmule-platform server/twilio.ts
"""

from __future__ import annotations

import re

import structlog
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client as TwilioClient

from src.db.models.driver import Driver
from src.settings.settings import get_settings

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}


class SmsServiceError(Exception):
    """Base exception for all SMS service failures."""


class SmsNotConfiguredError(SmsServiceError):
    """Raised when Twilio credentials are missing or contain placeholder values."""


class SmsAuthenticationError(SmsServiceError):
    """Raised when Twilio rejects the request due to invalid credentials (HTTP 401/403)."""


class SmsInvalidNumberError(SmsServiceError):
    """Raised when the destination phone number is invalid or unreachable (HTTP 400 / 21211 etc.)."""


class SmsDeliveryError(SmsServiceError):
    """Raised for all other Twilio API errors (rate limits, carrier issues, etc.)."""


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class SmsService:
    def __init__(self) -> None:
        settings = get_settings()
        self._account_sid: str = settings.TWILIO_ACCOUNT_SID
        self._auth_token: str = settings.TWILIO_AUTH_TOKEN
        self._from_number: str = settings.TWILIO_PHONE_NUMBER
        self._client: TwilioClient | None = None

    def is_configured(self) -> bool:
        """Return True only when all three Twilio credentials are present and non-placeholder."""
        return (
            bool(self._account_sid)
            and self._account_sid not in _PLACEHOLDER_VALUES
            and bool(self._auth_token)
            and self._auth_token not in _PLACEHOLDER_VALUES
            and bool(self._from_number)
            and self._from_number not in _PLACEHOLDER_VALUES
        )

    def _assert_configured(self) -> None:
        """Raise SmsNotConfiguredError immediately if credentials are missing or placeholder."""
        if not self.is_configured():
            raise SmsNotConfiguredError(
                "Twilio credentials are not configured. "
                "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_PHONE_NUMBER."
            )

    def _get_client(self) -> TwilioClient:
        if self._client is None:
            self._client = TwilioClient(self._account_sid, self._auth_token)
        return self._client

    @staticmethod
    def format_phone_number(phone: str) -> str:
        """
        Format phone number to E.164 format.
        Exact port of the JS formatPhoneNumber logic.
        """
        cleaned = phone.strip()

        # If already has +, just clean and return (preserve international format)
        if cleaned.startswith("+"):
            digits = re.sub(r"\D", "", cleaned[1:])
            return f"+{digits}"

        # Extract only digits
        digits = re.sub(r"\D", "", cleaned)

        # US numbers: 10 digits without country code
        if len(digits) == 10:
            return f"+1{digits}"

        # US numbers: 11 digits starting with 1
        if len(digits) == 11 and digits.startswith("1"):
            return f"+{digits}"

        # International numbers without + prefix
        if 10 <= len(digits) <= 15:
            return f"+{digits}"

        # Default: just prepend +
        return f"+{digits}"

    @staticmethod
    def get_hiring_sms_template(sms_type: str, params: dict) -> str:
        """
        Generate SMS message body from template type and params.
        Port of all 18 template cases from the TS getHiringSmsTemplate switch.
        """
        candidate_name = params.get("candidateName", "")
        first_name = candidate_name.split(" ")[0] if candidate_name else ""
        company = params.get("clientName") or "our company"
        custom_message = params.get("customMessage")
        application_link = params.get("applicationLink", "")
        interview_date = params.get("interviewDate", "")
        interview_time = params.get("interviewTime", "")
        interview_location = params.get("interviewLocation", "")
        screening_type = params.get("screeningType", "background")
        new_stage = params.get("newStage", "")

        templates: dict[str, str] = {
            "application_received": (
                f"Hi {first_name}! Your driver application with {company} "
                f"has been received. We'll review it and get back to you soon."
            ),
            "application_link": (
                f"Hi {first_name}! Please complete your driver application "
                f"for {company}: {application_link}"
            ),
            "screening_started": (
                f"Hi {first_name}! Your {screening_type} screening has started. "
                f"We'll notify you when it's complete."
            ),
            "screening_completed": (
                f"Hi {first_name}! Your {screening_type} screening is complete. "
                f"Our team will be in touch with next steps."
            ),
            "mvr_passed": (
                f"Hi {first_name}! Great news - your MVR (driving record) check "
                f"passed. We're moving forward with your application!"
            ),
            "mvr_failed": (
                f"Hi {first_name}! We've completed your MVR check and need to "
                f"discuss the results. Our team will contact you shortly."
            ),
            "psp_passed": (
                f"Hi {first_name}! Your PSP (safety history) check is complete. "
                f"You're cleared for the next stage of hiring!"
            ),
            "psp_failed": (
                f"Hi {first_name}! We've reviewed your PSP report and need to "
                f"discuss some items. Our team will reach out."
            ),
            "background_passed": (
                f"Hi {first_name}! Great news - your background check is clear. "
                f"You're moving to the final stages!"
            ),
            "background_failed": (
                f"Hi {first_name}! We've completed your background check and "
                f"need to discuss the results. Our team will contact you."
            ),
            "clearinghouse_passed": (
                f"Hi {first_name}! Your FMCSA Clearinghouse check shows no "
                f"violations. You're cleared to proceed with your application!"
            ),
            "clearinghouse_failed": (
                f"Hi {first_name}! Your FMCSA Clearinghouse check requires "
                f"review. Our team will be in touch to discuss next steps."
            ),
            "clearinghouse_consent_needed": (
                f"Hi {first_name}! Action required: Please log in to "
                f"clearinghouse.fmcsa.dot.gov and approve the consent request "
                f"from {company}. This is required to complete your hiring."
            ),
            "interview_scheduled": (
                f"Hi {first_name}! Your interview with {company} is scheduled "
                f"for {interview_date} at {interview_time}"
                f"{f' at {interview_location}' if interview_location else ''}. "
                f"Reply YES to confirm."
            ),
            "offer_extended": (
                f"Hi {first_name}! Great news from {company} - we'd like to "
                f"offer you a driving position! Our team will call you shortly "
                f"to discuss details."
            ),
            "documents_needed": (
                f"Hi {first_name}! We need additional documents to complete "
                f"your application with {company}. Please check your email "
                f"for details."
            ),
            "stage_update": (
                f"Hi {first_name}! Your application with {company} has "
                f"progressed to: {new_stage}. We'll keep you updated on "
                f"next steps."
            ),
            "welcome": (
                f"Welcome to the team, {first_name}! We're excited to have "
                f"you at {company}. Your orientation details will be sent "
                f"shortly."
            ),
        }

        return templates.get(
            sms_type,
            custom_message
            or f"Hi {first_name}! Update from {company} regarding your application.",
        )

    async def send_hiring_sms(
        self,
        driver: Driver,
        sms_type: str,
        params: dict,
    ) -> None:
        """Build message from template and send via Twilio.

        Raises:
            SmsNotConfiguredError: Twilio credentials missing or placeholder.
            SmsInvalidNumberError: Driver has no phone or number rejected by Twilio.
            SmsAuthenticationError: Twilio auth failure (bad credentials).
            SmsDeliveryError: Any other Twilio API error.
        """
        self._assert_configured()

        if not driver.phone:
            raise SmsInvalidNumberError(f"Driver {driver.id} has no phone number")

        message_body = self.get_hiring_sms_template(sms_type, params)
        await self._send(driver.phone, message_body)

    async def _send(self, to_phone: str | None, body: str) -> None:
        """Low-level send via Twilio SDK.

        Raises:
            SmsInvalidNumberError: Phone number is None/empty or Twilio rejects it as invalid.
            SmsAuthenticationError: Twilio returns HTTP 401 or 403.
            SmsDeliveryError: Any other TwilioRestException or unexpected error.
        """
        if not to_phone:
            raise SmsInvalidNumberError("No phone number provided")

        formatted = self.format_phone_number(to_phone)
        logger.info("sms_sending", to=formatted)

        try:
            client = self._get_client()
            message = client.messages.create(
                body=body,
                to=formatted,
                from_=self._from_number,
            )
            logger.info("sms_sent", sid=message.sid)
        except TwilioRestException as exc:
            logger.error(
                "sms_send_failed",
                error=str(exc),
                twilio_code=exc.code,
                twilio_status=exc.status,
            )
            # HTTP 401 / 403 → authentication failure
            if exc.status in (401, 403):
                raise SmsAuthenticationError(
                    f"Twilio authentication failed: {exc}"
                ) from exc
            # Twilio error codes for invalid/unreachable numbers:
            # 21211 (invalid 'To' number), 21212, 21214, 21215, 21216, 21217, 21219,
            # 21612 (cannot send with current To/From combo), 21614 (not a mobile number)
            if exc.code in (21211, 21214, 21215, 21216, 21217, 21219, 21612, 21614):
                raise SmsInvalidNumberError(
                    f"Invalid or unreachable phone number '{formatted}': {exc}"
                ) from exc
            raise SmsDeliveryError(f"Twilio delivery error: {exc}") from exc
        except Exception as exc:
            logger.error("sms_send_failed", error=str(exc))
            raise SmsDeliveryError(f"Unexpected SMS error: {exc}") from exc


# Module-level lazy singleton
_instance: SmsService | None = None


def get_sms_service() -> SmsService:
    global _instance
    if _instance is None:
        _instance = SmsService()
    return _instance
