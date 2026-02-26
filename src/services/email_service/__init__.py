"""
Multi-provider email service.

Supports Resend and AgentMail backends. The active provider is controlled by
the ``EMAIL_DEFAULT_PROVIDER`` setting (``"resend"`` or ``"agentmail"``).
"""

from __future__ import annotations

from src.services.email_service.agentmail_provider import AgentMailEmailService
from src.services.email_service.base import BaseEmailService
from src.services.email_service.resend_provider import ResendEmailService
from src.settings.settings import get_settings

settings = get_settings()

# Backwards-compat alias
EmailService = ResendEmailService

# ------------------------------------------------------------------
# Singletons
# ------------------------------------------------------------------
_resend_instance: ResendEmailService | None = None
_agentmail_instance: AgentMailEmailService | None = None


def get_resend_email_service() -> ResendEmailService:
    global _resend_instance
    if _resend_instance is None:
        _resend_instance = ResendEmailService()
    return _resend_instance


def get_agentmail_email_service() -> AgentMailEmailService:
    global _agentmail_instance
    if _agentmail_instance is None:
        _agentmail_instance = AgentMailEmailService()
    return _agentmail_instance


def get_email_service() -> BaseEmailService:
    """Return the default email service based on ``email_default_provider``."""
    provider = settings.email_default_provider.lower()
    if provider == "resend":
        return get_resend_email_service()
    return get_agentmail_email_service()


# Convenience module-level reference
default_email_service: BaseEmailService = get_email_service()

__all__ = [
    "BaseEmailService",
    "ResendEmailService",
    "AgentMailEmailService",
    "EmailService",
    "get_email_service",
    "get_resend_email_service",
    "get_agentmail_email_service",
    "default_email_service",
]
