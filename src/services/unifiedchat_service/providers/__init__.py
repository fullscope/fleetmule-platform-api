"""UnifiedChat external-provider adapters (Twilio, AgentMail, SMTP, ...)."""

from __future__ import annotations

from src.services.unifiedchat_service.providers.agentmail_provider import (
    AgentMailEmailService,
)
from src.services.unifiedchat_service.providers.smtp_provider import (
    SmtpEmailService,
    has_smtp_config,
)
from src.services.unifiedchat_service.providers.twilio_provider import TwilioService

_twilio_instance: TwilioService | None = None
_agentmail_instance: AgentMailEmailService | None = None
_smtp_instance: SmtpEmailService | None = None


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


def get_smtp_email_service() -> SmtpEmailService:
    global _smtp_instance
    if _smtp_instance is None:
        _smtp_instance = SmtpEmailService()
    return _smtp_instance


__all__ = [
    "get_agentmail_email_service",
    "get_smtp_email_service",
    "get_twilio_service",
    "has_smtp_config",
]
