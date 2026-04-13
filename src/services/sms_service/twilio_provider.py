"""Twilio SMS provider."""

from __future__ import annotations

import asyncio

import structlog
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client as TwilioClient

from src.services.sms_service.base import (
    _PLACEHOLDER_VALUES,
    BaseSmsService,
    SmsAuthenticationError,
    SmsDeliveryError,
    SmsInvalidNumberError,
    SmsNotConfiguredError,
)
from src.settings.settings import get_settings

logger = structlog.get_logger()


class TwilioSmsService(BaseSmsService):
    def __init__(self) -> None:
        settings = get_settings()
        if settings.DEBUG_MOCK_SMS_SERVICE:
            self._account_sid = ""
            self._auth_token = ""
            self._from_number = ""
            self._api_key_sid = ""
            self._api_key_secret = ""
            self._client = None
            logger.warning("debug_skipped_twilio_client_init_by_mock")
            return
        self._account_sid: str = settings.TWILIO_ACCOUNT_SID
        self._auth_token: str = settings.TWILIO_AUTH_TOKEN
        self._from_number: str = settings.TWILIO_PHONE_NUMBER
        # API Key auth (preferred) — falls back to Account SID + Auth Token
        self._api_key_sid: str = settings.TWILIO_API_KEY_SID
        self._api_key_secret: str = settings.TWILIO_API_KEY_SECRET
        self._client: TwilioClient | None = None

    def _has_api_key(self) -> bool:
        """Return True when API Key SID + Secret are present and non-placeholder."""
        return (
            bool(self._api_key_sid)
            and self._api_key_sid not in _PLACEHOLDER_VALUES
            and bool(self._api_key_secret)
            and self._api_key_secret not in _PLACEHOLDER_VALUES
        )

    def is_configured(self) -> bool:
        """Return True when phone + either API Key or Account credentials are present."""
        if not (
            bool(self._from_number) and self._from_number not in _PLACEHOLDER_VALUES
        ):
            return False
        # API Key auth (preferred)
        if self._has_api_key():
            return (
                bool(self._account_sid)
                and self._account_sid not in _PLACEHOLDER_VALUES
            )
        # Fallback: Account SID + Auth Token
        return (
            bool(self._account_sid)
            and self._account_sid not in _PLACEHOLDER_VALUES
            and bool(self._auth_token)
            and self._auth_token not in _PLACEHOLDER_VALUES
        )

    def _assert_configured(self) -> None:
        """Raise SmsNotConfiguredError immediately if credentials are missing or placeholder."""
        if not self.is_configured():
            raise SmsNotConfiguredError(
                "Twilio credentials are not configured. "
                "Set TWILIO_ACCOUNT_SID + TWILIO_PHONE_NUMBER and either "
                "TWILIO_API_KEY_SID + TWILIO_API_KEY_SECRET (recommended) "
                "or TWILIO_AUTH_TOKEN."
            )

    def _get_client(self) -> TwilioClient:
        if self._client is None:
            if self._has_api_key():
                # API Key auth: (key_sid, key_secret, account_sid)
                self._client = TwilioClient(
                    self._api_key_sid, self._api_key_secret, self._account_sid
                )
            else:
                # Account auth: (account_sid, auth_token)
                self._client = TwilioClient(self._account_sid, self._auth_token)
        return self._client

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
        logger.info("sms_sending", to=formatted, provider="twilio")

        try:
            client = self._get_client()
            message = await asyncio.to_thread(
                client.messages.create,
                body=body,
                to=formatted,
                from_=self._from_number,
            )
            logger.info("sms_sent", sid=message.sid, provider="twilio")
        except TwilioRestException as exc:
            logger.error(
                "sms_send_failed",
                error=str(exc),
                twilio_code=exc.code,
                twilio_status=exc.status,
                provider="twilio",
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
            logger.error("sms_send_failed", error=str(exc), provider="twilio")
            raise SmsDeliveryError(f"Unexpected SMS error: {exc}") from exc
