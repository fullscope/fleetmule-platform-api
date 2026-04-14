"""
Multi-provider SMS service.

Supports Twilio and AgentPhone backends.  The active provider is controlled by
the ``SMS_DEFAULT_PROVIDER`` setting (``"twilio"`` or ``"agentphone"``).
"""

from __future__ import annotations

from src.services.sms_service.agentphone_provider import AgentPhoneSmsService
from src.services.sms_service.base import (
    BaseSmsService,
    SmsAuthenticationError,
    SmsDeliveryError,
    SmsInvalidNumberError,
    SmsNotConfiguredError,
    SmsServiceError,
)
from src.services.sms_service.twilio_provider import TwilioSmsService
from src.settings.settings import get_settings

settings = get_settings()

# Backwards-compat alias — test mocks patch
# ``src.services.sms_service.SmsService.send_hiring_sms``.
# MUST stay in sync with the default returned by get_sms_service() (controlled
# by settings.sms_default_provider, default "twilio"). If the default changes,
# update this alias in the same commit or test-level mocks go stale silently.
SmsService = TwilioSmsService

# ------------------------------------------------------------------
# Singletons
# ------------------------------------------------------------------
_twilio_instance: TwilioSmsService | None = None
_agentphone_instance: AgentPhoneSmsService | None = None


def get_twilio_sms_service() -> TwilioSmsService:
    global _twilio_instance
    if _twilio_instance is None:
        _twilio_instance = TwilioSmsService()
    return _twilio_instance


def get_agentphone_sms_service() -> AgentPhoneSmsService:
    global _agentphone_instance
    if _agentphone_instance is None:
        _agentphone_instance = AgentPhoneSmsService()
    return _agentphone_instance


def get_sms_service() -> BaseSmsService:
    """Return the default SMS service based on ``sms_default_provider``."""
    provider = settings.sms_default_provider.lower()
    if provider == "agentphone":
        return get_agentphone_sms_service()
    return get_twilio_sms_service()


__all__ = [
    "BaseSmsService",
    "TwilioSmsService",
    "AgentPhoneSmsService",
    "SmsService",
    "SmsServiceError",
    "SmsNotConfiguredError",
    "SmsAuthenticationError",
    "SmsInvalidNumberError",
    "SmsDeliveryError",
    "get_sms_service",
    "get_twilio_sms_service",
    "get_agentphone_sms_service",
]
