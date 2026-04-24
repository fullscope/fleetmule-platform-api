"""UnifiedChat external-provider adapters (Twilio, AgentMail, ...)."""

from __future__ import annotations

from src.services.unifiedchat_service.providers.agentmail_provider import (
    AgentMailEmailService,
)
from src.services.unifiedchat_service.providers.twilio_provider import TwilioService

_twilio_instance: TwilioService | None = None
_agentmail_instance: AgentMailEmailService | None = None


def get_twilio_service() -> TwilioService:
    global _twilio_instance
    if _twilio_instance is None:
        _twilio_instance = TwilioService()
    return _twilio_instance


def get_agentmail_email_service() -> AgentMailEmailService:
    global _agentmail_instance
    if _agentmail_instance is None:
        _agentmail_instance = AgentMailEmailService()
    return _agentmail_instance


__all__ = ["get_twilio_service", "get_agentmail_email_service"]
