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
from src.settings import Settings
from src.settings.settings import get_settings

logger = structlog.get_logger()


def build_twilio_client(settings: Settings) -> TwilioClient | None:
    """Build a Twilio REST client from settings, or ``None`` if creds missing.

    Prefers API key auth (SID + Secret) when available; falls back to account
    SID + auth token. Placeholder values (empty / ``PLACEHOLDER`` /
    ``your_value_here``) are treated as missing.
    """
    account_sid = settings.TWILIO_ACCOUNT_SID
    auth_token = settings.TWILIO_AUTH_TOKEN.get_secret_value()
    api_key_sid = settings.TWILIO_API_KEY_SID
    api_key_secret = settings.TWILIO_API_KEY_SECRET.get_secret_value()

    has_account_sid = bool(account_sid) and account_sid not in _PLACEHOLDER_VALUES
    has_api_key = (
        bool(api_key_sid)
        and api_key_sid not in _PLACEHOLDER_VALUES
        and bool(api_key_secret)
        and api_key_secret not in _PLACEHOLDER_VALUES
    )
    has_auth_token = bool(auth_token) and auth_token not in _PLACEHOLDER_VALUES

    if not has_account_sid or not (has_api_key or has_auth_token):
        return None
    if has_api_key:
        return TwilioClient(api_key_sid, api_key_secret, account_sid)
    return TwilioClient(account_sid, auth_token)


class TwilioCallService(BaseCallService):
    def __init__(self) -> None:
        settings = get_settings()
        self._settings: Settings = settings
        self._from_number: str = settings.TWILIO_PHONE_NUMBER
        self._client: TwilioClient | None = None

    def is_configured(self) -> bool:
        if not (
            bool(self._from_number) and self._from_number not in _PLACEHOLDER_VALUES
        ):
            return False
        return build_twilio_client(self._settings) is not None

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
            client = build_twilio_client(self._settings)
            if client is None:
                raise CallNotConfiguredError(
                    "Twilio voice credentials are not configured."
                )
            self._client = client
        return self._client

    async def initiate_call(
        self,
        to_phone: str,
        from_phone: str,
        application_sid: str,
    ) -> str:
        """Place an outbound call via Twilio; returns call SID.

        Routes the call through the platform TwiML App so voice + status
        callback URLs come from the app's configuration, not per-call args.
        """
        if not to_phone:
            raise CallInvalidNumberError("No destination phone number provided")
        if not application_sid:
            raise CallNotConfiguredError(
                "Twilio TwiML App SID is missing on the inbox — "
                "voice is not provisioned for this inbox yet"
            )

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(
            from_phone or self._from_number
        )

        logger.info("call_initiating", to=formatted_to, from_=formatted_from)

        try:
            client = await asyncio.to_thread(self._get_client)
            call = await asyncio.to_thread(
                client.calls.create,
                to=formatted_to,
                from_=formatted_from,
                application_sid=application_sid,
            )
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
