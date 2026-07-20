"""UnifiedChat external-provider adapters (Twilio, AgentMail, SMTP, ...)."""

from __future__ import annotations

from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.providers.agentmail_provider import (
    AgentMailEmailService,
)
from src.services.unifiedchat_service.providers.imap_provider import (
    fetch_new_emails,
    has_imap_config,
)
from src.services.unifiedchat_service.providers.resend_provider import (
    ResendEmailService,
)
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralService,
    build_ringcentral_service_for_inbox,
    has_ringcentral_phone_config,
)
from src.services.unifiedchat_service.providers.smtp_provider import (
    SmtpEmailService,
    has_smtp_config,
)
from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioService,
    has_phone_config,
)

_twilio_instance: TwilioService | None = None
_agentmail_instance: AgentMailEmailService | None = None
_resend_instance: ResendEmailService | None = None
_smtp_instance: SmtpEmailService | None = None


def get_twilio_service() -> TwilioService:
    """Return the platform-default Twilio service (no inbox binding).

    Used by primary-inbox / system flows that send under the platform's
    Twilio account. Custom inboxes should use ``get_twilio_service_for_inbox``
    so traffic flows through the carrier's own sub-account.
    """
    global _twilio_instance
    if _twilio_instance is None:
        _twilio_instance = TwilioService()
    return _twilio_instance


def get_twilio_service_for_inbox(inbox: UcInbox) -> TwilioService:
    """Return a Twilio service bound to ``inbox``'s owning Twilio account.

    Not cached — the credentials live on the inbox row, so a stale
    instance would silently keep using old creds after the operator
    edits them in the settings modal.
    """
    return TwilioService(inbox=inbox)


def get_agentmail_email_service() -> AgentMailEmailService:
    global _agentmail_instance
    if _agentmail_instance is None:
        _agentmail_instance = AgentMailEmailService()
    return _agentmail_instance


def get_resend_email_service() -> ResendEmailService:
    global _resend_instance
    if _resend_instance is None:
        _resend_instance = ResendEmailService()
    return _resend_instance


def get_smtp_email_service() -> SmtpEmailService:
    global _smtp_instance
    if _smtp_instance is None:
        _smtp_instance = SmtpEmailService()
    return _smtp_instance


def get_ringcentral_service_for_inbox(inbox: UcInbox) -> RingCentralService:
    """RingCentral service bound to ``inbox``'s carrier credentials.

    RC has no platform-level account — every call is per-inbox. Not
    cached: credentials live on the inbox row and may be edited via the
    settings modal.
    """
    return build_ringcentral_service_for_inbox(inbox)


__all__ = [
    "fetch_new_emails",
    "get_agentmail_email_service",
    "get_resend_email_service",
    "get_ringcentral_service_for_inbox",
    "get_smtp_email_service",
    "get_twilio_service",
    "get_twilio_service_for_inbox",
    "has_imap_config",
    "has_phone_config",
    "has_ringcentral_phone_config",
    "has_smtp_config",
]
