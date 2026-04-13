"""AgentPhone SMS provider.

Uses raw HTTP (httpx) to call the AgentPhone REST API at
https://api.agentphone.to/v1 with Bearer token authentication.

NOTE: The agentphone SDK (v0.2.0) does not yet expose an SMS send method
(``AsyncAgentPhone`` supports agent/number management, calls, and reading
messages — but not outbound SMS).  Once the SDK adds a ``send_message()``
or equivalent, this provider should be updated to use it instead of raw
httpx.  See: https://pypi.org/project/agentphone/
"""

from __future__ import annotations

import httpx
import structlog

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

_AGENTPHONE_API_BASE = "https://api.agentphone.to/v1"


class AgentPhoneSmsService(BaseSmsService):
    def __init__(self) -> None:
        settings = get_settings()
        if settings.DEBUG_MOCK_SMS_SERVICE:
            self._api_key = ""
            self._agent_id = ""
            self._from_number = ""
            self._webhook_url = ""
            self.webhook_secret = ""
            logger.warning("debug_skipped_agentphone_client_init_by_mock")
            return
        cfg = settings.agentphone_sms
        self._api_key: str = cfg.api_key
        self._agent_id: str = cfg.agent_id
        self._from_number: str = cfg.phone_number
        self._webhook_url: str = cfg.webhook_url
        self.webhook_secret: str = cfg.webhook_secret
        self._ensure_webhook()

    def is_configured(self) -> bool:
        """Return True only when api_key, agent_id, and phone_number are present and non-placeholder."""
        return (
            bool(self._api_key)
            and self._api_key not in _PLACEHOLDER_VALUES
            and bool(self._agent_id)
            and self._agent_id not in _PLACEHOLDER_VALUES
            and bool(self._from_number)
            and self._from_number not in _PLACEHOLDER_VALUES
        )

    def _assert_configured(self) -> None:
        """Raise SmsNotConfiguredError immediately if credentials are missing or placeholder."""
        if not self.is_configured():
            raise SmsNotConfiguredError(
                "AgentPhone credentials are not configured. "
                "Set APP_AGENTPHONE_SMS__API_KEY, APP_AGENTPHONE_SMS__AGENT_ID, "
                "and APP_AGENTPHONE_SMS__PHONE_NUMBER."
            )

    def _ensure_webhook(self) -> None:
        """Auto-register webhook URL via AgentPhone SDK (idempotent).

        Called at init time when ``webhook_url`` is set. On success the
        returned (or existing) webhook secret is stored in ``self.webhook_secret``
        so the inbound handler can use it without reading from config again.

        All SDK errors are caught and logged as warnings — the service remains
        fully usable even when registration fails.
        """
        if not self._webhook_url or not self.is_configured():
            return

        try:
            from agentphone import AgentPhone, NotFoundError
        except ImportError:
            logger.warning(
                "agentphone_sdk_not_installed",
                hint="pip install agentphone",
            )
            return

        try:
            client = AgentPhone(api_key=self._api_key)

            # Check whether a webhook is already registered for this agent.
            existing = None
            try:
                existing = client.agents.get_webhook(self._agent_id)
            except NotFoundError:
                pass

            if existing and existing.url == self._webhook_url:
                # URL matches — reuse the existing secret, do not rotate.
                self.webhook_secret = existing.secret
                logger.info(
                    "agentphone_webhook_exists",
                    agent_id=self._agent_id,
                    url=self._webhook_url,
                )
                return

            # URL differs or no webhook set — register/update.
            webhook = client.agents.set_webhook(self._agent_id, url=self._webhook_url)
            self.webhook_secret = webhook.secret
            logger.info(
                "agentphone_webhook_registered",
                agent_id=self._agent_id,
                url=self._webhook_url,
                webhook_id=webhook.id,
            )
        except Exception as exc:
            logger.warning(
                "agentphone_webhook_registration_failed",
                error=str(exc),
                agent_id=self._agent_id,
                url=self._webhook_url,
            )

    async def _send(self, to_phone: str | None, body: str) -> None:
        """Low-level send via AgentPhone REST API.

        POST /v1/agents/{agent_id}/messages

        Creates a fresh ``httpx.AsyncClient`` per call to avoid resource leaks
        from long-lived singleton connections.

        Raises:
            SmsInvalidNumberError: Phone number is None/empty or rejected as invalid.
            SmsAuthenticationError: AgentPhone returns HTTP 401 or 403.
            SmsDeliveryError: Any other HTTP error or unexpected exception.
        """
        if not to_phone:
            raise SmsInvalidNumberError("No phone number provided")

        formatted = self.format_phone_number(to_phone)
        logger.info("sms_sending", to=formatted, provider="agentphone")

        try:
            async with httpx.AsyncClient(
                base_url=_AGENTPHONE_API_BASE,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=30.0,
            ) as client:
                response = await client.post(
                    f"/agents/{self._agent_id}/messages",
                    json={
                        "to": formatted,
                        "from": self._from_number,
                        "body": body,
                    },
                )

            if response.status_code in (401, 403):
                logger.error(
                    "sms_send_failed",
                    status=response.status_code,
                    provider="agentphone",
                )
                raise SmsAuthenticationError(
                    f"AgentPhone authentication failed: HTTP {response.status_code}"
                )

            if response.status_code == 422:
                error_detail = response.text
                logger.error(
                    "sms_send_failed",
                    status=response.status_code,
                    detail=error_detail,
                    provider="agentphone",
                )
                raise SmsInvalidNumberError(
                    f"Invalid or unreachable phone number '{formatted}': {error_detail}"
                )

            if not response.is_success:
                error_detail = response.text
                logger.error(
                    "sms_send_failed",
                    status=response.status_code,
                    detail=error_detail,
                    provider="agentphone",
                )
                raise SmsDeliveryError(
                    f"AgentPhone delivery error: HTTP {response.status_code}"
                )

            data = response.json()
            message_id = data.get("id") or data.get("message_id") or "unknown"
            logger.info("sms_sent", message_id=message_id, provider="agentphone")

        except (SmsAuthenticationError, SmsInvalidNumberError, SmsDeliveryError):
            raise
        except Exception as exc:
            logger.error("sms_send_failed", error=str(exc), provider="agentphone")
            raise SmsDeliveryError(f"Unexpected SMS error: {exc}") from exc
