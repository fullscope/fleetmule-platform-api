"""Voice call service — Twilio provider."""

from __future__ import annotations

from src.services.call_service.base import (
    BaseCallService,
    CallAuthenticationError,
    CallDeliveryError,
    CallInvalidNumberError,
    CallNotConfiguredError,
    CallServiceError,
)
from src.services.call_service.twilio_provider import TwilioCallService

_twilio_instance: TwilioCallService | None = None


def get_twilio_call_service() -> TwilioCallService:
    global _twilio_instance
    if _twilio_instance is None:
        _twilio_instance = TwilioCallService()
    return _twilio_instance


def get_call_service() -> BaseCallService:
    return get_twilio_call_service()


__all__ = [
    "BaseCallService",
    "TwilioCallService",
    "CallServiceError",
    "CallNotConfiguredError",
    "CallAuthenticationError",
    "CallInvalidNumberError",
    "CallDeliveryError",
    "get_call_service",
    "get_twilio_call_service",
]
