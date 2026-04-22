"""
Abstract base Voice Call service — provider-agnostic interface and
all exception types. Mirrors src.services.sms_service.base.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import structlog

logger = structlog.get_logger()

_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}


class CallServiceError(Exception):
    """Base exception for all voice call service failures."""


class CallNotConfiguredError(CallServiceError):
    """Raised when voice credentials are missing or contain placeholder values."""


class CallAuthenticationError(CallServiceError):
    """Raised when the provider rejects the request due to invalid credentials."""


class CallInvalidNumberError(CallServiceError):
    """Raised when the destination phone number is invalid or unreachable."""


class CallDeliveryError(CallServiceError):
    """Raised for all other provider API errors."""


class BaseCallService(ABC):
    """Provider-agnostic voice call service."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True only when all required credentials are present."""

    @abstractmethod
    async def initiate_call(
        self,
        to_phone: str,
        from_phone: str,
        application_sid: str,
    ) -> str:
        """Initiate an outbound call and return the provider call SID.

        The call is routed through the platform's TwiML App (identified by
        ``application_sid``), which owns the webhook URLs — so individual
        call sites don't need to know the voice/status callback paths.

        Raises:
            CallInvalidNumberError: Phone number is None/empty or rejected.
            CallAuthenticationError: Provider returns HTTP 401 or 403.
            CallDeliveryError: Any other provider API error.
        """

    def _assert_configured(self) -> None:
        if not self.is_configured():
            raise CallNotConfiguredError(
                "Voice call service is not configured. "
                "Set the required Twilio credentials."
            )
