"""Send a carrier's compliance mail through its own UnifiedChat inbox.

Core decides *where* PEV requests and new-hire insurance notices come from
(``fleetmule_core.services.compliance_sender``) but cannot perform a
carrier-scoped send itself — contacts, conversations and per-inbox transport
(the carrier's own mailbox over SMTP, the Gmail API or Microsoft Graph;
otherwise AgentMail or Resend) live here. This module is the implementation
core calls back into; :func:`register` installs it at startup.

Sending through the carrier's inbox is what makes the thread carrier-scoped:
the outbound message is recorded as a UnifiedChat message, the agent replies to
the carrier's own address, and the reply threads into the same conversation.
Only that carrier's members can see it, which is precisely why this path —
unlike the shared global mailbox — is safe to surface in UnifiedChat at all.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_inbox import UcInbox
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)


async def send_via_carrier_inbox(
    db: AsyncSession,
    *,
    inbox_id: int,
    to_email: str,
    subject: str,
    body_html: str,
    sender_user_id: int | None = None,
) -> dict | None:
    """Send one compliance email from ``inbox_id`` and record it.

    Returns the provider ids plus the conversation the message landed in, in the
    shape ``fleetmule_core.services.compliance_sender.extract_send_ids``
    expects. Returns ``None`` when the inbox has gone away or lost its address,
    which tells core to fall back to the global mailbox rather than fail the
    send outright.

    Raises on a genuine delivery failure so the caller records the attempt as
    failed — a silent ``None`` there would quietly reroute a carrier's mail
    through the shared mailbox.
    """
    inbox = await UcInbox.find(db, inbox_id)
    if inbox is None or not inbox.email:
        logger.warning(
            "compliance_channel_inbox_unusable",
            inbox_id=inbox_id,
            has_inbox=inbox is not None,
        )
        return None

    from src.services.unifiedchat_service.builders.contact_inbox_builder import (
        ContactInboxBuilder,
    )
    from src.services.unifiedchat_service.builders.conversation_builder import (
        ConversationBuilder,
    )
    from src.services.unifiedchat_service.email.send import SendEmailService
    from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox

    contact, _ = await ContactInboxBuilder(
        db=db,
        inbox_id=inbox.id,
        source_id=to_email,
        carrier_id=inbox.carrier_id,
    ).find_or_create(email=to_email)

    conversation, _created = await ConversationBuilder(
        db=db,
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        lock_to_single=inbox.lock_to_single_conversation,
    ).find_or_create(additional_attributes={"last_subject": subject})

    # Honour the inbox's own transport choice, including a carrier inbox that
    # opted into sending through the platform's mailbox.
    transport_inbox = await resolve_transport_inbox(db, inbox, "email")

    service = SendEmailService(
        db=db,
        inbox=inbox,
        conversation=conversation,
        transport_inbox=transport_inbox,
    )
    message = await service.send_text(
        # ``content`` is the plain-text stand-in shown in list views; the real
        # body rides in ``body_html``.
        content=subject,
        sender_id=sender_user_id,
        content_attributes={"subject": subject, "body_html": body_html},
    )

    attrs = message.content_attributes or {}
    logger.info(
        "compliance_email_sent_via_carrier_inbox",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        conversation_id=conversation.id,
        uc_message_id=message.id,
        transport=attrs.get("transport"),
        to=to_email,
    )
    # Both ids are best-effort and transport-dependent, which is why the
    # carrier-inbox fallback in ``handle_inbound_reply`` still has to exist:
    #
    # * ``id`` is the RFC Message-ID on SMTP and Gmail (which reads back the
    #   one it actually delivered) and on Graph when Exchange kept the header
    #   we composed; AgentMail and Resend return their own ids instead, which a
    #   replying client never quotes.
    # * ``thread_id`` is reported by the mailbox APIs — Gmail's ``threadId``,
    #   Exchange's ``conversationId`` — and by AgentMail; SMTP and Resend have
    #   no such concept and leave it empty.
    #
    # Passing whichever exist gives the reply an exact route home instead of
    # the (inbox, counterparty) guess, which is all a reply from a colleague's
    # address or a shared agency mailbox would otherwise have — and it has
    # none.
    return {
        "id": message.source_id,
        "thread_id": attrs.get("mail_thread_id") or None,
        "conversation_id": conversation.id,
        "uc_message_id": message.id,
    }


async def resolve_wire_sender(db: AsyncSession, inbox: UcInbox) -> str | None:
    """Return the address email from ``inbox`` actually goes out from.

    Usually ``inbox.email``, but a carrier inbox can route its email channel
    through the platform primary inbox — then the platform's address is what
    the recipient sees in ``From`` and replies to. Core needs to know, because
    an inbox that doesn't send as itself can't host a carrier-scoped compliance
    thread; see :mod:`fleetmule_core.services.compliance_sender`.

    Returns ``None`` when the transport can't be resolved (an inbox asking for
    the platform default before the primary inbox exists), which core reads as
    "not its own address" and routes around.
    """
    from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox

    try:
        transport = await resolve_transport_inbox(db, inbox, "email")
    except Exception:
        logger.warning(
            "compliance_channel_transport_unresolved",
            inbox_id=inbox.id,
            exc_info=True,
        )
        return None
    return transport.email


def register() -> None:
    """Install this module as core's carrier-inbox compliance sender."""
    from fleetmule_core.services.compliance_sender import (
        register_channel_sender,
        register_wire_sender_resolver,
    )

    register_channel_sender(send_via_carrier_inbox)
    register_wire_sender_resolver(resolve_wire_sender)
    logger.info("compliance_channel_sender_registered")
