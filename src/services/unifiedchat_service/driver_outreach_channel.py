"""Send fleetmule-core's winter-chain question to a driver through the Inbox.

Core owns who is asked and what the answer means
(``fleetmule_core.services.chains_outreach_service``); the send itself needs
UnifiedChat — contact, conversation, per-inbox transport — which lives here.
:func:`register` installs :func:`send_to_driver` as core's driver sender.

The question goes out from the carrier's default inbox, as a normal
conversation linked to the driver, so the team can read the thread and the
driver's reply threads back into it. The reply is then matched to the question
by the contact's ``driver_id`` (see ``events/listeners/chains_outreach_reply``),
which is why the contact is created or backfilled with that link here.

There is deliberately no fallback to the platform's shared number or mailbox:
a reply to the shared number reaches no carrier-scoped contact, so the answer
would never be read. Core records ``no_inbox`` instead.
"""

from __future__ import annotations

import html

import structlog
from fleetmule_core.services.chains_outreach_service import (
    DriverContact,
    register_driver_message_sender,
)
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)


class ContactBlocked(Exception):
    """The driver's Inbox contact is blocked; nothing is sent to it."""


class ContactLinkedElsewhere(Exception):
    """The driver's phone/email belongs to a contact linked to another driver.

    The reply would be matched by that contact's driver and could confirm (and
    tag) someone else's units, so nothing is sent — the same refusal to guess as
    ``contact_resolver.find_driver_for_phone``.
    """


async def send_to_driver(
    db: AsyncSession,
    *,
    client_id: int,
    driver: DriverContact,
    channel: str,
    body: str,
    subject: str,
    sender_user_id: int | None,
) -> int | None:
    """Send ``body`` to ``driver`` on ``channel``; return the conversation id.

    ``None`` when the carrier has no inbox, or its inbox has no number (SMS) or
    address (email) to send from. Raises on a provider failure, a blocked
    contact, or a contact linked to another driver, which core records as
    ``send_failed``.
    """
    from fleetmule_core.models.uc_conversation import ConversationStatus
    from fleetmule_core.services.uc_inbox_defaults import get_carrier_default_inbox

    from src.services.unifiedchat_service.builders.conversation_builder import (
        ConversationBuilder,
    )
    from src.services.unifiedchat_service.contact_resolver import (
        find_or_create_contact,
        normalize_phone,
    )
    from src.services.unifiedchat_service.email.send import SendEmailService
    from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
    from src.services.unifiedchat_service.sms.send import sms_send_service

    inbox = await get_carrier_default_inbox(db, client_id)
    if inbox is None:
        return None

    try:
        transport = await resolve_transport_inbox(
            db, inbox, "phone" if channel == "sms" else "email"
        )
    except Exception:
        # An inbox asking for the platform default before one exists.
        logger.warning(
            "chains_outreach_transport_unresolved",
            inbox_id=inbox.id,
            channel=channel,
            exc_info=True,
        )
        return None
    if channel == "sms" and not transport.phone_number:
        return None
    if channel == "email" and not (transport.email or transport.agentmail_mailbox_id):
        return None

    # Both identifiers, so the driver has one contact whichever channel they
    # answer on; the driver link is what the reply is matched by.
    contact = await find_or_create_contact(
        db=db,
        email=driver.email,
        phone_number=driver.phone,
        name=driver.name or None,
        carrier_id=inbox.carrier_id,
        driver_id=driver.driver_id,
        channel=channel,
    )
    if contact.is_blocked:
        raise ContactBlocked(f"contact {contact.id} is blocked")
    if contact.driver_id != driver.driver_id:
        # An operator linked this phone/email to someone else. The reply would
        # be read as that person's and could tag their units, so nothing goes
        # out and the row shows as ``send_failed``.
        logger.warning(
            "chains_outreach_contact_linked_elsewhere",
            contact_id=contact.id,
            driver_id=driver.driver_id,
            linked_driver_id=contact.driver_id,
        )
        raise ContactLinkedElsewhere(
            f"contact {contact.id} is linked to driver {contact.driver_id}"
        )

    conversation, _created = await ConversationBuilder(
        db=db,
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        lock_to_single=inbox.lock_to_single_conversation,
    ).find_or_create(status=ConversationStatus.open)

    if channel == "sms":
        message = await sms_send_service(
            db=db, inbox=inbox, conversation=conversation, transport_inbox=transport
        ).send_text(
            content=body,
            sender_id=sender_user_id,
            to_phone=normalize_phone(driver.phone),
        )
    else:
        message = await SendEmailService(
            db=db, inbox=inbox, conversation=conversation, transport_inbox=transport
        ).send_text(
            # ``content`` is the plain preview the Inbox lists; the email's
            # HTML part is built here from the same words.
            content=body,
            sender_id=sender_user_id,
            content_attributes={
                "subject": subject,
                "body_html": f"<p>{html.escape(body)}</p>",
            },
        )

    logger.info(
        "chains_outreach_message_sent",
        client_id=client_id,
        driver_id=driver.driver_id,
        channel=channel,
        conversation_id=conversation.id,
        uc_message_id=message.id,
    )
    return conversation.id


def register() -> None:
    """Install :func:`send_to_driver` as core's driver sender."""
    register_driver_message_sender(send_to_driver)
    logger.info("chains_outreach_sender_registered")
