"""Outbound lawyer notifications for dispute escalation.

Lives in the API layer (not `fleetmule-core`) because it routes through
UnifiedInbox — `UcConversation` / `UcContact` / `SendEmailService` /
`SendSmsService` are API-side concerns and must not leak into the shared
domain layer.

Public entry point: :func:`notify_lawyer_after_escalation`.

The escalation state change (status, lawyer link, task, audit log) is
performed by :func:`fleetmule_core.services.dispute_service.escalate_to_lawyer`
**before** this function runs and is already committed by the time we get
here. Outbound delivery is therefore best-effort — individual channel
failures are logged but never re-raised, so the caller's HTTP response
still reflects the successful state change.

Contact / conversation identity
-------------------------------
A lawyer is represented by **one** ``UcContact`` per carrier holding both
email + phone, and that contact has **one** open ``UcConversation`` per
inbox. Both the email and SMS messages dispatched here land in that single
conversation (UnifiedChat scopes conversations by ``(inbox_id,
contact_id)``, not by channel). The contact is resolved primarily by email
(the required field on `Lawyer`); a legacy phone-only row, if any, is
reused and back-filled with the email on the first email notification, so
we never accidentally split a lawyer across two contacts.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass

import sqlalchemy as sa
import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.dispute import Dispute, Lawyer
from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType
from fleetmule_core.models.user import User
from fleetmule_core.services.docs.pdf import pdf_service
from fleetmule_core.services.email_templates import (
    Cta,
    render_branded_email,
    sanitize_display_name,
)
from fleetmule_core.settings import get_settings
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.contact_resolver import (
    normalize_phone,
    phone_column_matches,
)
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.inbox_resolver import resolve_transport_inbox
from src.services.unifiedchat_service.sms.send import sms_send_service

logger = structlog.get_logger(__name__)


@dataclass
class LawyerNotificationResult:
    email_sent: bool = False
    sms_sent: bool = False
    email_error: str | None = None
    sms_error: str | None = None
    contact_id: int | None = None
    conversation_id: int | None = None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def notify_lawyer_after_escalation(
    db: AsyncSession,
    dispatcher,
    *,
    carrier: Carrier,
    current_user: User,
    dispute: Dispute,
    lawyer: Lawyer,
    message_to_lawyer: str | None = None,
) -> LawyerNotificationResult:
    """Send the lawyer escalation notice via UnifiedInbox.

    Resolves a single ``UcContact`` + ``UcConversation`` for the lawyer
    (shared by both channels), then sends email + SMS (when a phone is on
    file). Each channel is isolated so one failure doesn't block the other.
    """
    result = LawyerNotificationResult()

    # Resolve inbox + contact + conversation up-front so both channels share
    # them. If any of these setup steps fail, neither channel can send —
    # mark fully-failed but never raise.
    #
    # We look up the carrier's own custom inbox directly: this path runs
    # from a system context (no acting user) and we want the lawyer's
    # conversation to land on the carrier's queue — which is also where
    # the frontend's "Go to inbox" affordance navigates via
    # ``useDefaultInbox(carrierId)``.
    try:
        inbox = await _resolve_carrier_inbox(db, carrier.id)
    except Exception as exc:
        logger.exception(
            "dispute_lawyer_notify_inbox_resolve_failed",
            dispute_id=dispute.id,
            lawyer_id=lawyer.id,
        )
        result.email_error = str(exc)
        result.sms_error = str(exc) if lawyer.phone else None
        return result

    try:
        contact = await _find_or_upsert_lawyer_contact(
            db, carrier_id=carrier.id, lawyer=lawyer
        )
    except Exception as exc:
        logger.exception(
            "dispute_lawyer_notify_contact_resolve_failed",
            dispute_id=dispute.id,
            lawyer_id=lawyer.id,
        )
        result.email_error = str(exc)
        result.sms_error = str(exc) if lawyer.phone else None
        return result

    if contact.is_blocked:
        msg = f"Lawyer contact {contact.id} is blocked"
        result.email_error = msg
        result.sms_error = msg if lawyer.phone else None
        return result

    try:
        conversation, _created = await ConversationBuilder(
            db=db,
            inbox_id=inbox.id,
            contact_id=contact.id,
            carrier_id=inbox.carrier_id,
            lock_to_single=inbox.lock_to_single_conversation,
        ).find_or_create(status=ConversationStatus.open)
    except Exception as exc:
        logger.exception(
            "dispute_lawyer_notify_conversation_resolve_failed",
            dispute_id=dispute.id,
            lawyer_id=lawyer.id,
            contact_id=contact.id,
        )
        result.email_error = str(exc)
        result.sms_error = str(exc) if lawyer.phone else None
        return result

    result.contact_id = contact.id
    result.conversation_id = conversation.id

    portal_url = _portal_url(dispute.id)
    sender_name = _sender_display_name(current_user)
    sender_email = current_user.email

    # ----- Email -----
    if lawyer.email:
        try:
            await _send_email(
                db=db,
                dispatcher=dispatcher,
                inbox=inbox,
                conversation=conversation,
                current_user=current_user,
                carrier=carrier,
                dispute=dispute,
                lawyer=lawyer,
                message=message_to_lawyer,
                portal_url=portal_url,
                sender_name=sender_name,
                sender_email=sender_email,
            )
            result.email_sent = True
        except Exception as exc:
            logger.exception(
                "dispute_lawyer_notify_email_failed",
                dispute_id=dispute.id,
                lawyer_id=lawyer.id,
            )
            result.email_error = str(exc)

    # ----- SMS -----
    if lawyer.phone:
        try:
            await _send_sms(
                db=db,
                dispatcher=dispatcher,
                inbox=inbox,
                conversation=conversation,
                current_user=current_user,
                carrier=carrier,
                dispute=dispute,
                lawyer=lawyer,
                message=message_to_lawyer,
                portal_url=portal_url,
                sender_name=sender_name,
                sender_email=sender_email,
            )
            result.sms_sent = True
        except Exception as exc:
            logger.exception(
                "dispute_lawyer_notify_sms_failed",
                dispute_id=dispute.id,
                lawyer_id=lawyer.id,
            )
            result.sms_error = str(exc)

    return result


# ---------------------------------------------------------------------------
# Channel implementations (share inbox + conversation)
# ---------------------------------------------------------------------------


async def _send_email(
    *,
    db: AsyncSession,
    dispatcher,
    inbox: UcInbox,
    conversation: UcConversation,
    current_user: User,
    carrier: Carrier,
    dispute: Dispute,
    lawyer: Lawyer,
    message: str | None,
    portal_url: str,
    sender_name: str | None,
    sender_email: str | None,
) -> None:
    transport_inbox = await resolve_transport_inbox(db, inbox, "email")

    attachments, attached_filenames = await _build_evidence_attachments(db, dispute)

    body_text, body_html = _build_email_body(
        lawyer=lawyer,
        dispute=dispute,
        message=message,
        portal_url=portal_url,
        sender_email=sender_email,
        attached_filenames=attached_filenames,
    )

    service = SendEmailService(
        db=db,
        inbox=inbox,
        conversation=conversation,
        transport_inbox=transport_inbox,
    )
    sent_message = await service.send_text(
        content=body_text,
        sender_id=current_user.id,
        sender_name=sender_name,
        sender_email=sender_email,
        content_attributes={
            "subject": f"Fleetmule — {carrier.name} — Dispute #{dispute.id} assigned",
            "body_html": body_html,
            "dispute_id": dispute.id,
            "channel": ChannelType.email,
        },
        attachments=attachments or None,
    )

    await _dispatch_message_events(dispatcher, conversation, inbox, sent_message)


async def _send_sms(
    *,
    db: AsyncSession,
    dispatcher,
    inbox: UcInbox,
    conversation: UcConversation,
    current_user: User,
    carrier: Carrier,
    dispute: Dispute,
    lawyer: Lawyer,
    message: str | None,
    portal_url: str,
    sender_name: str | None,
    sender_email: str | None,
) -> None:
    transport_inbox = await resolve_transport_inbox(db, inbox, "phone")
    if not transport_inbox.phone_number:
        raise RuntimeError("Inbox not configured for SMS")

    body = _build_sms_body(
        carrier=carrier,
        lawyer=lawyer,
        dispute=dispute,
        message=message,
        portal_url=portal_url,
        sender_email=sender_email,
    )

    service = sms_send_service(
        db=db,
        inbox=inbox,
        conversation=conversation,
        transport_inbox=transport_inbox,
    )
    sent_message = await service.send_text(
        content=body,
        sender_id=current_user.id,
        sender_name=sender_name,
        sender_email=sender_email,
    )

    await _dispatch_message_events(dispatcher, conversation, inbox, sent_message)


async def _dispatch_message_events(dispatcher, conversation, inbox, message) -> None:
    await dispatcher.dispatch(
        UcEventType.MESSAGE_CREATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": conversation.inbox_id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "channel_type": message.channel_type,
            "event": UcEventType.MESSAGE_CREATED.value,
        },
    )
    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": conversation.carrier_id,
            "inbox_id": inbox.id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )


# ---------------------------------------------------------------------------
# Inbox lookup (always the carrier's custom inbox, never the system primary)
# ---------------------------------------------------------------------------


async def _resolve_carrier_inbox(db: AsyncSession, carrier_id: int) -> UcInbox:
    """Return the carrier's custom UnifiedChat inbox.

    Lawyer notifications run from a system context (no acting user), so
    we look up the carrier inbox directly rather than going through a
    user-scoped resolver. The frontend's
    `useDefaultInbox(channel, carrierId)` resolves to the same carrier
    inbox, which keeps "Go to inbox" pointing at the existing conversation.
    """
    result = await db.exec(
        select(UcInbox)
        .where(
            UcInbox.type == UcInboxType.custom,
            UcInbox.carrier_id == carrier_id,
        )
        .limit(1)
    )
    inbox = result.first()
    if inbox is None:
        raise RuntimeError(
            f"No UnifiedChat inbox is provisioned for carrier {carrier_id}"
        )
    return inbox


# ---------------------------------------------------------------------------
# Contact lookup / upsert (single contact per lawyer, holding both channels)
# ---------------------------------------------------------------------------


async def _find_or_upsert_lawyer_contact(
    db: AsyncSession, *, carrier_id: int, lawyer: Lawyer
) -> UcContact:
    """Return a single UcContact for the lawyer with both email + phone set.

    Lookup order:
      1. Carrier-scoped contact whose email matches the lawyer's (case-insensitive).
      2. Carrier-scoped contact whose phone_number matches the lawyer's.

    If a match is found, missing channel fields and the name are back-filled
    so future sends on either channel resolve to the same row. Otherwise we
    create a new contact populated with both channels.

    The phone number is normalized to E.164 (``+1XXXXXXXXXX`` for NANP)
    before storage and lookup so it matches what the frontend's
    ``normalizeUsPhone`` sends when a user clicks "Go to inbox" — without
    this, a lawyer stored as ``(555) 555-0100`` would be stored verbatim
    and never match the frontend's ``+15555550100`` lookup, producing
    duplicate contacts and conversations.
    """
    email = (lawyer.email or "").strip()
    phone_raw = (lawyer.phone or "").strip()
    phone = BaseSmsService.format_phone_number(phone_raw) if phone_raw else ""

    found: UcContact | None = None

    if email:
        result = await db.exec(
            select(UcContact)
            .where(
                UcContact.carrier_id == carrier_id,
                sa.func.lower(UcContact.email) == email.lower(),
            )
            .limit(1)
        )
        found = result.first()

    if found is None and phone:
        # Digit comparison so a lawyer stored as "(212) 555-0100" is found by
        # the E.164 number, and vice versa.
        phone_condition = phone_column_matches(UcContact.phone_number, phone)
        if phone_condition is not None:
            result = await db.exec(
                select(UcContact)
                .where(
                    UcContact.carrier_id == carrier_id,
                    phone_condition,
                )
                .limit(1)
            )
            found = result.first()

    if found is not None:
        dirty = False
        if email and not found.email:
            found.email = email
            dirty = True
        if phone and not found.phone_number:
            found.phone_number = phone
            dirty = True
        if lawyer.name and not found.name:
            found.name = lawyer.name.strip()
            dirty = True
        # A row created by the public inbox-start flow may still be flagged
        # as a guest — promote it once we know it belongs to a known lawyer.
        if found.is_guest:
            found.is_guest = False
            dirty = True
        if dirty:
            await found.save(db)
            logger.info(
                "uc_contact_backfilled_for_lawyer",
                contact_id=found.id,
                carrier_id=carrier_id,
                lawyer_id=lawyer.id,
            )
        return found

    contact = UcContact(
        name=(lawyer.name or "").strip() or None,
        email=email or None,
        # Stored E.164 like every other UnifiedChat write path — a raw value
        # here is a row the inbound resolver cannot find.
        phone_number=normalize_phone(phone),
        is_guest=False,
        carrier_id=carrier_id,
    )
    await contact.save(db)
    logger.info(
        "uc_contact_created_for_lawyer",
        contact_id=contact.id,
        carrier_id=carrier_id,
        lawyer_id=lawyer.id,
        has_email=bool(email),
        has_phone=bool(phone),
    )
    return contact


# ---------------------------------------------------------------------------
# Body composition + helpers
# ---------------------------------------------------------------------------


def _portal_url(dispute_id: int) -> str:
    base = get_settings().FRONTEND_BASE_URL.rstrip("/")
    return f"{base}/compliance/disputes/{dispute_id}"


def _sender_display_name(user: User) -> str | None:
    parts = [getattr(user, "first_name", None), getattr(user, "last_name", None)]
    return " ".join(p for p in parts if p) or None


async def _build_evidence_attachments(
    db: AsyncSession, dispute: Dispute
) -> tuple[list[dict], list[str]]:
    """Generate violation + inspection PDFs to attach to the lawyer email.

    Returns ``(provider_payload, filenames_for_body)``. Both lists are
    empty when the underlying violation row can't be loaded — the
    notification still goes out without attachments rather than failing.
    PDF generation runs in a worker thread because WeasyPrint is sync.
    """
    violation_result = await db.exec(
        select(FmcsaViolation).where(FmcsaViolation.id == dispute.violation_id)
    )
    violation = violation_result.one_or_none()
    if violation is None:
        logger.warning(
            "dispute_lawyer_notify_violation_missing",
            dispute_id=dispute.id,
            violation_id=dispute.violation_id,
        )
        return [], []

    inspection_result = await db.exec(
        select(FmcsaInspection).where(FmcsaInspection.id == violation.inspection_id)
    )
    inspection = inspection_result.one_or_none()

    inspection_violations: list[FmcsaViolation] = []
    if inspection is not None:
        siblings = await db.exec(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection.id)
        )
        inspection_violations = list(siblings.all())

    loop = asyncio.get_running_loop()
    attachments: list[dict] = []
    filenames: list[str] = []

    try:
        violation_pdf = await loop.run_in_executor(
            None,
            lambda: pdf_service.generate_violation_report_pdf(
                violation=violation,
                inspection=inspection,
                dispute=dispute,
            ),
        )
        violation_name = f"violation_report_{violation.id}.pdf"
        attachments.append(
            {
                "content": base64.b64encode(violation_pdf).decode(),
                "filename": violation_name,
                "content_type": "application/pdf",
            }
        )
        filenames.append(violation_name)
    except Exception:
        logger.exception(
            "dispute_lawyer_notify_violation_pdf_failed",
            dispute_id=dispute.id,
            violation_id=violation.id,
        )

    if inspection is not None:
        try:
            inspection_pdf = await loop.run_in_executor(
                None,
                lambda: pdf_service.generate_inspection_report_pdf(
                    inspection=inspection,
                    violations=inspection_violations,
                    dispute=dispute,
                ),
            )
            inspection_name = f"inspection_report_{inspection.report_number}.pdf"
            attachments.append(
                {
                    "content": base64.b64encode(inspection_pdf).decode(),
                    "filename": inspection_name,
                    "content_type": "application/pdf",
                }
            )
            filenames.append(inspection_name)
        except Exception:
            logger.exception(
                "dispute_lawyer_notify_inspection_pdf_failed",
                dispute_id=dispute.id,
                inspection_id=inspection.id,
            )

    return attachments, filenames


def _build_sms_body(
    *,
    carrier: Carrier,
    lawyer: Lawyer,
    dispute: Dispute,
    message: str | None,
    portal_url: str,
    sender_email: str | None,
) -> str:
    """Return a plain-text SMS body for the lawyer notification.

    Mirrors the email's informational content but omits any attachment
    references — SMS can't carry file attachments, and pointing the lawyer
    to filenames they can't open would just be noise. The portal link is
    the canonical place to retrieve the violation/inspection PDFs.
    """
    summary = dispute.summary or "(no summary provided)"
    actor = sender_email or "Fleetmule"
    greeting_name = (lawyer.name or "").strip() or "Counsel"

    lines = [
        f"Fleetmule: Hello {greeting_name},",
        f"You have been assigned to FMCSA dispute #{dispute.id} for {carrier.name}.",
        f"Summary: {summary}",
    ]
    if message:
        lines.append(f"Message: {message}")
    lines.append(f"Review: {portal_url}")
    lines.append(f"Reply here or contact {actor}.")
    return "\n".join(lines)


def _build_email_body(
    *,
    lawyer: Lawyer,
    dispute: Dispute,
    message: str | None,
    portal_url: str,
    sender_email: str | None,
    attached_filenames: list[str] | None = None,
) -> tuple[str, str]:
    """Return (plain_text_body, html_body) for the lawyer notification email.

    ``html_body`` is wrapped in Fleetmule's branded layout
    (``render_branded_email``) — logo header, a "Review Dispute" CTA button
    mirroring the portal link already in the copy, and the standard footer.
    This sender is transactional (a lawyer has just been assigned to a
    dispute) so it carries no List-Unsubscribe headers — naturally true here
    since the UnifiedChat mailbox-provider transport this sender goes
    through never adds them regardless of what ``render_branded_email``
    outputs.

    ``render_branded_email`` also returns a plain-text alternative, but it
    is **not** forwarded to the recipient: this sender is dispatched via
    UnifiedChat's ``SendEmailService``/mailbox-provider transport
    (``compliance_channel``-style ``send_text`` -> ``_dispatch_send`` ->
    each provider's ``send_unifiedchat_email``), and that whole chain's
    signature carries only ``body_html`` — no provider in
    ``services/unifiedchat_service/providers/`` accepts a text/plain part.
    ``text_body`` below is used solely as the UnifiedChat message's
    ``content`` (the conversation list-view preview), not as a MIME
    text/plain alternative. Wiring a real text/plain part through that
    transport touches ``SendEmailService`` and every mailbox provider and is
    out of scope for this content-only migration.
    """
    import html as _html

    raw_summary = dispute.summary or "(no summary provided)"
    raw_actor = sender_email or "Fleetmule"
    attached = attached_filenames or []
    lawyer_display_name = sanitize_display_name(lawyer.name)

    text_lines = [
        f"Hello {lawyer_display_name},",
        "",
        f"You have been assigned to assist with FMCSA violation dispute #{dispute.id}.",
        "",
        f"Summary: {raw_summary}",
    ]
    if message:
        text_lines += ["", f"Message: {message}"]
    if attached:
        text_lines += [
            "",
            "Attached reports:",
            *(f"  - {name}" for name in attached),
        ]
    text_lines += [
        "",
        f"Please review the case and respond at: {portal_url}",
        "",
        f"You can reply to this thread or contact us at {raw_actor}.",
        "",
        "Thank you,",
        "Fleetmule Compliance Team",
    ]
    text_body = "\n".join(text_lines)

    safe_lawyer_name = _html.escape(lawyer_display_name)
    safe_summary = _html.escape(raw_summary)
    safe_message = _html.escape(message) if message else ""
    safe_actor = _html.escape(raw_actor)

    message_block = (
        f"<p><strong>Message:</strong><br>{safe_message}</p>" if safe_message else ""
    )

    attachments_block = ""
    if attached:
        items = "".join(f"<li>{_html.escape(name)}</li>" for name in attached)
        attachments_block = f"<p><strong>Attached reports:</strong></p><ul>{items}</ul>"

    html_body = (
        f"<p>Hello {safe_lawyer_name},</p>"
        f"<p>You have been assigned to assist with FMCSA violation dispute "
        f"<strong>#{dispute.id}</strong>.</p>"
        f"<p><strong>Summary:</strong><br>{safe_summary}</p>"
        f"{message_block}"
        f"{attachments_block}"
        f"<p>Please review the case and respond using the button below.</p>"
        f"<p>You can reply to this thread or contact us at "
        f"<a href='mailto:{safe_actor}'>{safe_actor}</a>.</p>"
        f"<p>Thank you,<br>Fleetmule Compliance Team</p>"
    )

    rendered = render_branded_email(
        title=f"Dispute #{dispute.id} Assigned",
        body_html=html_body,
        cta=Cta(label="Review Dispute", url=portal_url),
        # The body invites the lawyer to reply on-thread, so the footer must
        # not say "do not reply". Requires fleetmule-core > v0.73.0 (reply_ok).
        reply_ok=True,
    )

    return text_body, rendered.html
