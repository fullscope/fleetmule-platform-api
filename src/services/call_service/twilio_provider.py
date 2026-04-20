"""Twilio voice call provider."""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client as TwilioClient

from src.services.call_service.base import (
    _PLACEHOLDER_VALUES,
    BaseCallService,
    CallAuthenticationError,
    CallDeliveryError,
    CallInvalidNumberError,
    CallNotConfiguredError,
)
from src.settings.settings import get_settings

logger = structlog.get_logger()


class TwilioCallService(BaseCallService):
    def __init__(self) -> None:
        settings = get_settings()
        self._account_sid: str = settings.TWILIO_ACCOUNT_SID
        self._auth_token: str = settings.TWILIO_AUTH_TOKEN
        self._from_number: str = settings.TWILIO_PHONE_NUMBER
        self._api_key_sid: str = settings.TWILIO_API_KEY_SID
        self._api_key_secret: str = settings.TWILIO_API_KEY_SECRET
        self._client: TwilioClient | None = None

    def _has_api_key(self) -> bool:
        return (
            bool(self._api_key_sid)
            and self._api_key_sid not in _PLACEHOLDER_VALUES
            and bool(self._api_key_secret)
            and self._api_key_secret not in _PLACEHOLDER_VALUES
        )

    def is_configured(self) -> bool:
        if not (
            bool(self._from_number) and self._from_number not in _PLACEHOLDER_VALUES
        ):
            return False
        if self._has_api_key():
            return (
                bool(self._account_sid) and self._account_sid not in _PLACEHOLDER_VALUES
            )
        return (
            bool(self._account_sid)
            and self._account_sid not in _PLACEHOLDER_VALUES
            and bool(self._auth_token)
            and self._auth_token not in _PLACEHOLDER_VALUES
        )

    def _assert_configured(self) -> None:
        if not self.is_configured():
            raise CallNotConfiguredError(
                "Twilio voice credentials are not configured. "
                "Set TWILIO_ACCOUNT_SID + TWILIO_PHONE_NUMBER and either "
                "TWILIO_API_KEY_SID + TWILIO_API_KEY_SECRET (recommended) "
                "or TWILIO_AUTH_TOKEN."
            )

    def _get_client(self) -> TwilioClient:
        if self._client is None:
            if self._has_api_key():
                self._client = TwilioClient(
                    self._api_key_sid, self._api_key_secret, self._account_sid
                )
            else:
                self._client = TwilioClient(self._account_sid, self._auth_token)
        return self._client

    async def initiate_call(
        self,
        to_phone: str,
        from_phone: str,
        voice_url: str,
        status_callback_url: str | None = None,
    ) -> str:
        """Place an outbound call via Twilio; returns call SID."""
        if not to_phone:
            raise CallInvalidNumberError("No destination phone number provided")

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(
            from_phone or self._from_number
        )

        logger.info("call_initiating", to=formatted_to, from_=formatted_from)

        try:
            client = await asyncio.to_thread(self._get_client)
            kwargs: dict = {
                "to": formatted_to,
                "from_": formatted_from,
                "url": voice_url,
            }
            if status_callback_url:
                kwargs["status_callback"] = status_callback_url
                kwargs["status_callback_method"] = "POST"
                kwargs["status_callback_event"] = [
                    "initiated",
                    "ringing",
                    "answered",
                    "completed",
                ]
            call = await asyncio.to_thread(client.calls.create, **kwargs)
            logger.info("call_initiated", sid=call.sid)
            return call.sid
        except TwilioRestException as exc:
            logger.error(
                "call_initiate_failed",
                error=str(exc),
                twilio_code=exc.code,
                twilio_status=exc.status,
            )
            if exc.status in (401, 403):
                raise CallAuthenticationError(
                    f"Twilio authentication failed: {exc}"
                ) from exc
            if exc.code in (21211, 21214, 21215, 21216, 21217, 21219, 21612, 21614):
                raise CallInvalidNumberError(
                    f"Invalid or unreachable phone number '{formatted_to}': {exc}"
                ) from exc
            raise CallDeliveryError(f"Twilio call error: {exc}") from exc
        except Exception as exc:
            logger.error("call_initiate_failed", error=str(exc))
            raise CallDeliveryError(f"Unexpected call error: {exc}") from exc
