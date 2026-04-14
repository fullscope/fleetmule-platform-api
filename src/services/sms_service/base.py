"""
Abstract base SMS service — provider-agnostic interface, shared helpers, and
all exception types.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import structlog
from fleetmule_core.models.driver import Driver

from src.settings.settings import get_settings

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Placeholder sentinel values — credentials containing these are treated as
# unconfigured regardless of whether the field is non-empty.
# ---------------------------------------------------------------------------

_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}

# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


class SmsServiceError(Exception):
    """Base exception for all SMS service failures."""


class SmsNotConfiguredError(SmsServiceError):
    """Raised when SMS credentials are missing or contain placeholder values."""


class SmsAuthenticationError(SmsServiceError):
    """Raised when the provider rejects the request due to invalid credentials (HTTP 401/403)."""


class SmsInvalidNumberError(SmsServiceError):
    """Raised when the destination phone number is invalid or unreachable."""


class SmsDeliveryError(SmsServiceError):
    """Raised for all other provider API errors (rate limits, carrier issues, etc.)."""


# ---------------------------------------------------------------------------
# Abstract base service
# ---------------------------------------------------------------------------


class BaseSmsService(ABC):
    """Provider-agnostic SMS service with shared domain helpers."""

    # Default webhook secret — overridden by providers that support
    # auto-registration (e.g. AgentPhoneSmsService._ensure_webhook()).
    webhook_secret: str = ""

    # ------------------------------------------------------------------
    # Hook for providers that support webhook auto-registration
    # ------------------------------------------------------------------

    def _ensure_webhook(self) -> None:  # noqa: B027
        """Override in providers that support webhook auto-registration."""

    # ------------------------------------------------------------------
    # Abstract interface — each provider must implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True only when all required credentials are present and non-placeholder."""

    @abstractmethod
    async def _send(self, to_phone: str | None, body: str) -> None:
        """Low-level send via the concrete provider.

        Raises:
            SmsInvalidNumberError: Phone number is None/empty or rejected as invalid.
            SmsAuthenticationError: Provider returns HTTP 401 or 403.
            SmsDeliveryError: Any other provider API error.
        """

    # ------------------------------------------------------------------
    # Concrete helpers shared across all providers
    # ------------------------------------------------------------------

    def _assert_configured(self) -> None:
        """Raise SmsNotConfiguredError immediately if credentials are missing or placeholder."""
        if not self.is_configured():
            raise SmsNotConfiguredError(
                "SMS service is not configured. "
                "Set the required credentials for the active SMS provider."
            )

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
            "consent_link": (
                f"Hi {first_name}! Please complete your consent forms "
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
        """Build message from template and send via the active provider.

        Raises:
            SmsNotConfiguredError: Credentials missing or placeholder.
            SmsInvalidNumberError: Driver has no phone or number rejected by provider.
            SmsAuthenticationError: Provider auth failure (bad credentials).
            SmsDeliveryError: Any other provider API error.
        """
        settings = get_settings()
        mock = settings.DEBUG_MOCK_SMS_SERVICE

        if not mock:
            self._assert_configured()

        if not driver.phone:
            raise SmsInvalidNumberError(f"Driver {driver.id} has no phone number")

        message_body = self.get_hiring_sms_template(sms_type, params)

        if mock:
            logger.warning(
                "debug_skipped_sms_sending_by_mock",
                to=driver.phone,
                sms_type=sms_type,
                body_preview=message_body[:80],
                driver_id=driver.id,
            )
            return

        await self._send(driver.phone, message_body)
