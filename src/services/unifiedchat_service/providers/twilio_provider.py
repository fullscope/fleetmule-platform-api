"""Twilio provider — voice calls and SMS."""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client as TwilioClient

from src.services.unifiedchat_service.sms.initialize import sms_status_callback_url
from src.settings import Settings
from src.settings.settings import get_settings

logger = structlog.get_logger()

_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}
_INVALID_NUMBER_CODES = (21211, 21214, 21215, 21216, 21217, 21219, 21612, 21614)


class TwilioServiceError(Exception):
    """Base exception for all Twilio service failures (voice and SMS)."""


class TwilioNotConfiguredError(TwilioServiceError):
    """Raised when Twilio credentials are missing or contain placeholder values."""


class TwilioAuthenticationError(TwilioServiceError):
    """Raised when Twilio rejects the request due to invalid credentials."""


class TwilioInvalidNumberError(TwilioServiceError):
    """Raised when the destination phone number is invalid or unreachable."""


class TwilioDeliveryError(TwilioServiceError):
    """Raised for all other Twilio API errors."""


def build_twilio_client(settings: Settings) -> TwilioClient | None:
    """Build a Twilio REST client from settings, or ``None`` if creds missing.

    Prefers API key auth (SID + Secret) when available; falls back to account
    SID + auth token. Placeholder values (empty / ``PLACEHOLDER`` /
    ``your_value_here``) are treated as missing.
    """
    account_sid = settings.unifiedchat.twilio.account_sid
    auth_token = settings.unifiedchat.twilio.auth_token.get_secret_value()
    api_key_sid = settings.unifiedchat.twilio.api_key_sid
    api_key_secret = settings.unifiedchat.twilio.api_key_secret.get_secret_value()
    return _build_client(account_sid, auth_token, api_key_sid, api_key_secret)


def has_phone_config(inbox: UcInbox) -> bool:
    """Return True when a custom inbox has its own Twilio credentials.

    Used to decide whether platform-paid SMS/voice usage should be tracked
    against the carrier: a carrier inbox that brings its own Twilio account
    is billed by Twilio directly, so we don't count it against platform
    usage limits.
    """
    if inbox.type == UcInboxType.primary:
        return False

    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

    creds = get_phone_credentials(inbox)
    account_sid = creds.get("twilio_account_sid") or ""
    has_account_sid = bool(account_sid) and account_sid not in _PLACEHOLDER_VALUES
    auth_token = creds.get("twilio_auth_token") or ""
    api_key_sid = creds.get("twilio_api_key_sid") or ""
    api_key_secret = creds.get("twilio_api_key_secret") or ""
    has_api_key = (
        bool(api_key_sid)
        and api_key_sid not in _PLACEHOLDER_VALUES
        and bool(api_key_secret)
        and api_key_secret not in _PLACEHOLDER_VALUES
    )
    has_auth_token = bool(auth_token) and auth_token not in _PLACEHOLDER_VALUES
    return has_account_sid and (has_api_key or has_auth_token)


def build_twilio_client_for_inbox(inbox: UcInbox) -> TwilioClient | None:
    """Build a REST client for the inbox's owning Twilio account.

    Custom inboxes use the carrier's encrypted credentials stored on the
    phone channel config. The primary inbox falls back to settings.
    Returns ``None`` if credentials aren't configured.
    """
    if inbox.type == UcInboxType.primary:
        return build_twilio_client(get_settings())

    # Local import — `inbox_channels` imports from this module's package
    # in the other direction at module-init time only via the calls/
    # initialize entrypoint, but importing here defers any risk.
    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

    creds = get_phone_credentials(inbox)
    return _build_client(
        account_sid=creds["twilio_account_sid"],
        auth_token=creds["twilio_auth_token"],
        api_key_sid=creds["twilio_api_key_sid"],
        api_key_secret=creds["twilio_api_key_secret"],
    )


def get_twilio_basic_auth_for_inbox(inbox: UcInbox) -> tuple[str, str] | None:
    """Return an HTTP Basic auth pair for downloading Twilio-hosted media.

    Inbound MMS media URLs (``api.twilio.com/.../Media/...``) authenticate the
    same way as any Twilio REST request. This mirrors :func:`_build_client`'s
    preference: use the API Key SID + Secret when present (an account may have
    no ``auth_token`` configured), otherwise fall back to Account SID + Auth
    Token. Custom inboxes use their carrier's stored credentials; the primary
    inbox falls back to settings. Returns ``None`` when no usable pair exists.
    """
    if inbox.type == UcInboxType.primary:
        twilio = get_settings().unifiedchat.twilio
        account_sid = twilio.account_sid
        auth_token = twilio.auth_token.get_secret_value()
        api_key_sid = twilio.api_key_sid
        api_key_secret = twilio.api_key_secret.get_secret_value()
    else:
        from src.services.unifiedchat_service.inbox_channels import (
            get_phone_credentials,
        )

        creds = get_phone_credentials(inbox)
        account_sid = creds.get("twilio_account_sid") or ""
        auth_token = creds.get("twilio_auth_token") or ""
        api_key_sid = creds.get("twilio_api_key_sid") or ""
        api_key_secret = creds.get("twilio_api_key_secret") or ""

    def _usable(value: str) -> bool:
        return bool(value) and value not in _PLACEHOLDER_VALUES

    # Prefer API key auth (username=API Key SID, password=API Key Secret) —
    # this is valid HTTP Basic auth for api.twilio.com even without an
    # account auth token.
    if _usable(api_key_sid) and _usable(api_key_secret):
        return api_key_sid, api_key_secret
    if _usable(account_sid) and _usable(auth_token):
        return account_sid, auth_token
    return None


def _build_client(
    account_sid: str,
    auth_token: str,
    api_key_sid: str,
    api_key_secret: str,
) -> TwilioClient | None:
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


class TwilioService:
    """Outbound voice calls and SMS via Twilio.

    Can be bound to a specific ``UcInbox`` so calls/SMS are issued under
    the carrier's own Twilio sub-account. The unbound form (constructed
    with no inbox) uses the platform settings credentials and is reserved
    for the primary inbox / system-level flows like hiring SMS.
    """

    def __init__(self, inbox: UcInbox | None = None) -> None:
        self._inbox: UcInbox | None = inbox
        self._settings: Settings = get_settings()
        if inbox is not None and inbox.type != UcInboxType.primary:
            self._from_number: str = inbox.phone_number or ""
        else:
            self._from_number = self._settings.unifiedchat.twilio.phone_number
        self._client: TwilioClient | None = None

    def is_configured(self) -> bool:
        if not (
            bool(self._from_number) and self._from_number not in _PLACEHOLDER_VALUES
        ):
            return False
        return self._build_client() is not None

    def _build_client(self) -> TwilioClient | None:
        if self._inbox is not None:
            return build_twilio_client_for_inbox(self._inbox)
        return build_twilio_client(self._settings)

    def _get_client(self) -> TwilioClient:
        if self._client is None:
            client = self._build_client()
            if client is None:
                raise TwilioNotConfiguredError("Twilio credentials are not configured.")
            self._client = client
        return self._client

    async def send_sms(
        self,
        to_phone: str,
        body: str,
        from_phone: str | None = None,
        media_urls: list[str] | None = None,
    ):
        """Send an outbound SMS/MMS via Twilio; returns the Twilio message.

        Args:
            to_phone: Destination phone number. Formatted to E.164.
            body: Message content.
            from_phone: Optional sender number. Falls back to the configured
                platform number.
            media_urls: Optional list of publicly-reachable URLs to attach as
                MMS media. Twilio fetches each URL server-side, so the links
                must be accessible without our auth header (e.g. presigned S3).

        Raises:
            TwilioInvalidNumberError: ``to_phone`` is empty or rejected by Twilio.
            TwilioNotConfiguredError: Twilio credentials or from-number missing.
            TwilioAuthenticationError: Twilio returns HTTP 401 or 403.
            TwilioDeliveryError: Any other Twilio API error.
        """
        if not to_phone:
            raise TwilioInvalidNumberError("No destination phone number provided")

        from_number = from_phone or self._from_number
        if not from_number or from_number in _PLACEHOLDER_VALUES:
            raise TwilioNotConfiguredError("Twilio from-number is not configured.")

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(from_number)

        create_kwargs: dict = {
            "body": body,
            "to": formatted_to,
            "from_": formatted_from,
        }
        if media_urls:
            create_kwargs["media_url"] = media_urls
        # Without it the message stays "sent" whatever happens to it: a
        # carrier rejection or an unreachable handset is only ever reported
        # to this callback.
        status_callback = sms_status_callback_url(get_settings().API_BASE_URL)
        if status_callback:
            create_kwargs["status_callback"] = status_callback

        try:
            client = await asyncio.to_thread(self._get_client)
            msg = await asyncio.to_thread(
                lambda: client.messages.create(**create_kwargs)
            )
            logger.info(
                "sms_sent",
                sid=msg.sid,
                to=formatted_to,
                num_media=len(media_urls) if media_urls else 0,
            )
            return msg
        except TwilioRestException as exc:
            logger.error(
                "sms_send_failed",
                error=str(exc),
                twilio_code=exc.code,
                twilio_status=exc.status,
            )
            if exc.status in (401, 403):
                raise TwilioAuthenticationError(
                    f"Twilio authentication failed: {exc}"
                ) from exc
            if exc.code in _INVALID_NUMBER_CODES:
                raise TwilioInvalidNumberError(
                    f"Invalid or unreachable phone number '{formatted_to}': {exc}"
                ) from exc
            raise TwilioDeliveryError(f"Twilio SMS error: {exc}") from exc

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
            raise TwilioInvalidNumberError("No destination phone number provided")
        if not application_sid:
            raise TwilioNotConfiguredError(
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
                raise TwilioAuthenticationError(
                    f"Twilio authentication failed: {exc}"
                ) from exc
            if exc.code in _INVALID_NUMBER_CODES:
                raise TwilioInvalidNumberError(
                    f"Invalid or unreachable phone number '{formatted_to}': {exc}"
                ) from exc
            raise TwilioDeliveryError(f"Twilio call error: {exc}") from exc
        except Exception as exc:
            logger.error("call_initiate_failed", error=str(exc))
            raise TwilioDeliveryError(f"Unexpected call error: {exc}") from exc
