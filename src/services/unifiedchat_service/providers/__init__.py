"""UnifiedChat external-provider adapters (Twilio, AgentMail, Gmail, Graph, ...).

Besides constructing the adapters, this module is where a carrier inbox's
*mailbox transport* is chosen.  A mailbox connected by consent is driven
through that provider's own API — Gmail REST for Google, Microsoft Graph for
Microsoft — while username/password inboxes use IMAP/SMTP.  The split is forced
by what each OAuth grant can actually do, not by preference; see
``gmail_provider`` and ``graph_provider``.

Callers ask for "the incoming mail for this inbox", or "the sender for this
inbox", and get it.  The branch lives here so no transport imports another and
no worker or send path has to know which is in play.
"""

from __future__ import annotations

from typing import Any

from fleetmule_core.models.uc_inbox import UcInbox

from src.services.unifiedchat_service.email_oauth import (
    PROVIDER_GOOGLE,
    account_email_from_tokens,
)
from src.services.unifiedchat_service.inbox_channels import (
    MAILBOX_TRANSPORT_GMAIL_API,
    MAILBOX_TRANSPORT_GRAPH_API,
    get_mailbox_transport,
    uses_vendor_mail_api,
)
from src.services.unifiedchat_service.providers.agentmail_provider import (
    AgentMailEmailService,
)
from src.services.unifiedchat_service.providers.gmail_provider import (
    GmailEmailService,
    fetch_account_email,
    fetch_new_messages,
    has_gmail_api_config,
)
from src.services.unifiedchat_service.providers.graph_provider import (
    GraphEmailService,
    has_graph_api_config,
)
from src.services.unifiedchat_service.providers.graph_provider import (
    fetch_account_email as fetch_graph_account_email,
)
from src.services.unifiedchat_service.providers.graph_provider import (
    fetch_new_messages as fetch_new_graph_messages,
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
_gmail_instance: GmailEmailService | None = None
_graph_instance: GraphEmailService | None = None


# ---------------------------------------------------------------------------
# Mailbox transport dispatch
# ---------------------------------------------------------------------------


def has_incoming_email_config(inbox: UcInbox) -> bool:
    """True when ``inbox`` has enough configuration to be polled for mail."""
    transport = get_mailbox_transport(inbox)
    if transport == MAILBOX_TRANSPORT_GMAIL_API:
        return has_gmail_api_config(inbox)
    if transport == MAILBOX_TRANSPORT_GRAPH_API:
        return has_graph_api_config(inbox)
    return has_imap_config(inbox)


def sends_from_own_mailbox(inbox: UcInbox) -> bool:
    """True when outbound mail leaves from the carrier's mailbox, not ours.

    The question billing and inbox resolution actually mean when they ask about
    SMTP: is this carrier's own account carrying the message, or is the
    platform sending on their behalf through AgentMail/Resend?  A mailbox on a
    provider API sends from the carrier's account while having no SMTP
    configuration at all, so ``has_smtp_config`` alone would answer this
    backwards for every connected Gmail and Outlook inbox.
    """
    return uses_vendor_mail_api(inbox) or has_smtp_config(inbox)


def fetch_incoming_email(inbox: UcInbox) -> list[dict]:
    """Return canonical payloads for mail that arrived since the last poll.

    Blocking — call via ``asyncio.to_thread``.  Mutates ``inbox`` in memory
    (sync watermark, and any renewed OAuth access token) for the caller to
    persist, exactly as the underlying transports document.
    """
    transport = get_mailbox_transport(inbox)
    if transport == MAILBOX_TRANSPORT_GMAIL_API:
        return fetch_new_messages(inbox)
    if transport == MAILBOX_TRANSPORT_GRAPH_API:
        return fetch_new_graph_messages(inbox)
    return fetch_new_emails(inbox)


def get_mailbox_email_service(
    inbox: UcInbox,
) -> GmailEmailService | GraphEmailService | SmtpEmailService:
    """Return the sender that transmits from ``inbox``'s own mailbox.

    All three expose the same ``send_unifiedchat_email`` surface as
    ``AgentMailEmailService``, so the caller only needs this to pick one.
    """
    transport = get_mailbox_transport(inbox)
    if transport == MAILBOX_TRANSPORT_GMAIL_API:
        return get_gmail_email_service()
    if transport == MAILBOX_TRANSPORT_GRAPH_API:
        return get_graph_email_service()
    return get_smtp_email_service()


def resolve_oauth_account_email(provider_key: str, tokens: dict[str, Any]) -> str:
    """Return the mailbox address a fresh OAuth grant belongs to.

    Google grants request no identity scope — asking for ``openid``/``email``
    purely to learn an address the Gmail API already exposes would widen the
    consent screen for nothing — so those resolve through ``users.getProfile``.

    Microsoft resolves through Graph for a different reason: ``/me.mail`` is the
    mailbox's primary SMTP address, which is what Graph puts in ``From`` when it
    sends.  The ``id_token`` claims are a fallback rather than the first choice
    because they carry the sign-in identity, and a tenant is free to give a
    mailbox a UPN that is not the address its mail leaves from.

    Without an address the connect flow has nothing to write to ``inbox.email``,
    so the mailbox can't be a carrier's default and its own replies won't match
    back to it — hence two sources rather than one.
    """
    access_token = tokens.get("access_token") or ""
    if provider_key == PROVIDER_GOOGLE:
        return fetch_account_email(access_token)
    return fetch_graph_account_email(access_token) or account_email_from_tokens(tokens)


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


def get_gmail_email_service() -> GmailEmailService:
    global _gmail_instance
    if _gmail_instance is None:
        _gmail_instance = GmailEmailService()
    return _gmail_instance


def get_graph_email_service() -> GraphEmailService:
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = GraphEmailService()
    return _graph_instance


def get_ringcentral_service_for_inbox(inbox: UcInbox) -> RingCentralService:
    """RingCentral service bound to ``inbox``'s carrier credentials.

    RC has no platform-level account — every call is per-inbox. Not
    cached: credentials live on the inbox row and may be edited via the
    settings modal.
    """
    return build_ringcentral_service_for_inbox(inbox)


__all__ = [
    "fetch_incoming_email",
    "fetch_new_emails",
    "fetch_graph_account_email",
    "fetch_new_graph_messages",
    "fetch_new_messages",
    "get_agentmail_email_service",
    "get_gmail_email_service",
    "get_graph_email_service",
    "get_mailbox_email_service",
    "get_resend_email_service",
    "get_ringcentral_service_for_inbox",
    "get_smtp_email_service",
    "get_twilio_service",
    "get_twilio_service_for_inbox",
    "has_gmail_api_config",
    "has_graph_api_config",
    "has_imap_config",
    "has_incoming_email_config",
    "has_phone_config",
    "has_ringcentral_phone_config",
    "has_smtp_config",
    "resolve_oauth_account_email",
    "sends_from_own_mailbox",
]
