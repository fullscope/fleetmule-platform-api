"""Capture an inbound email onto the compliance record it replies to.

Two independent paths deliver inbound mail and both must run this: the webhook
worker (:mod:`src.workers.tasks.uc_email`) for platform-owned mailboxes that
AgentMail/Resend push to us, and the mailbox poller
(:mod:`src.workers.tasks.uc_imap_poll`) for carrier inboxes that read their own
mail — over IMAP, the Gmail API or Microsoft Graph. Neither task owns the logic
— an employer's PEV answer or an agent's insurance reply has to land on its
``PevRequest`` / ``InsuranceNotification`` regardless of which pipe carried it.

It also answers the follow-up question only the webhook path has: whether the
message may become a UnifiedChat conversation at all. Mail delivered to the
shared compliance mailbox must not, correlated or not — see
:attr:`ComplianceReplyOutcome.stop` and
:mod:`fleetmule_core.services.compliance_inbox`.

The outbound counterpart is :mod:`.compliance_channel`.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class ComplianceReplyOutcome:
    """What correlation found, and whether UnifiedChat may see the message."""

    pev_response_id: int | None = None
    insurance_response_id: int | None = None
    #: Delivered to a platform-owned mailbox shared by every carrier.
    on_global_compliance_inbox: bool = False

    @property
    def correlated(self) -> bool:
        """True when the reply was captured onto a compliance record."""
        return (
            self.pev_response_id is not None or self.insurance_response_id is not None
        )

    @property
    def stop(self) -> bool:
        """True when the caller must not hand the message to UnifiedChat.

        Only the shared compliance mailbox stops, and it stops whether or not
        the reply correlated: that mailbox serves every carrier, so letting it
        fall through would resolve the thread onto whichever carrier already
        claims the sender as a contact — exposing one carrier's compliance
        reply to another. A reply that reached a *carrier's own* inbox is
        already carrier-scoped and continues on, having been captured here
        either way.
        """
        return self.on_global_compliance_inbox


async def capture_compliance_reply(
    db: AsyncSession,
    payload: dict,
    *,
    carrier_inbox_email: str | None = None,
    carrier_id: int | None = None,
) -> ComplianceReplyOutcome:
    """Correlate ``payload`` to a PEV request or insurance notice and record it.

    ``payload`` is the canonical inbound-email dict every provider normalizes
    to. ``carrier_inbox_email`` is the carrier inbox the message was actually
    fetched for — pass it on the poll path, where the polled mailbox is known
    for certain and is more trustworthy than a ``To`` header that forwarding
    may have rewritten. Webhook callers leave it unset and the delivery
    addresses stand in.

    ``carrier_id`` is that mailbox's owner, and confines the match to its own
    compliance records: mail in a carrier's mailbox cannot be answering another
    carrier's request, so nothing legitimate is excluded and a thread id minted
    per-mailbox by Gmail or Exchange can never carry a reply across tenants.
    The webhook path has no equivalent — the shared mailbox serves everyone —
    and passes nothing, keeping its existing behaviour.

    One inbound message answers at most one outbound request, but both features
    are asked before anything is written: on a carrier inbox the only available
    correlation is (inbox, counterparty), which a PEV request and an insurance
    notice to the same address share. Trying PEV first and stopping on a hit
    filed every such reply as a PEV response.
    ``compliance_correlation.pick_best_match`` picks between the claims instead.
    """
    from fleetmule_core.services.compliance_correlation import pick_best_match
    from fleetmule_core.services.compliance_inbox import (
        has_compliance_recipient,
        is_compliance_inbox_address,
    )

    to_addresses = payload.get("to_addresses") or []
    # The reply tag rides on any address the message was delivered to, CC
    # included — an employer may reply-all.
    recipients = list(to_addresses) + (payload.get("cc_addresses") or [])

    on_global_compliance_inbox = has_compliance_recipient(to_addresses)

    # Delivery addresses that are NOT the shared mailbox belong to a single
    # carrier, which lets the reply be matched on (inbox, counterparty) when
    # every id-based route misses. Must stay empty for the global mailbox,
    # where one address serves everyone — see ``match_inbound_reply``.
    if on_global_compliance_inbox:
        carrier_inbox_addresses: list[str] = []
    else:
        carrier_inbox_addresses = list(to_addresses)
        if carrier_inbox_email and not is_compliance_inbox_address(carrier_inbox_email):
            if carrier_inbox_email not in carrier_inbox_addresses:
                carrier_inbox_addresses.append(carrier_inbox_email)

    subject = payload.get("subject") or None
    correlation = {
        "thread_id": payload.get("thread_id") or None,
        "in_reply_to": payload.get("in_reply_to"),
        "recipients": recipients,
        "from_email": payload.get("from_address") or None,
        "carrier_inbox_addresses": carrier_inbox_addresses,
        "client_id": carrier_id,
    }
    reply = {
        "thread_id": correlation["thread_id"],
        "from_email": correlation["from_email"],
        "subject": subject,
        "body_text": payload.get("body_text") or None,
        "body_html": payload.get("body_html") or None,
        "message_id": payload.get("message_id") or None,
    }
    to_address = to_addresses[0] if to_addresses else ""

    # Ask both features who the reply belongs to — PEV employer replies and
    # insurance-agent replies correlate the same four ways (signed tag, thread
    # id, in-reply-to, carrier inbox) — then record it against the single
    # winner. Matching is side-effect free precisely so this comparison can
    # happen first.
    from fleetmule_core.services import insurance_notification_service
    from fleetmule_core.services.pev_service import pev_service

    match = pick_best_match(
        [
            await pev_service.match_inbound_reply(db, **correlation),
            await insurance_notification_service.match_inbound_reply(db, **correlation),
        ],
        reply_subject=subject,
    )

    if match is not None and match.kind == "pev":
        pev_response = await pev_service.record_inbound_reply(
            db, match.record_id, per_reply_task=False, **reply
        )
        if pev_response is not None:
            # The reply is recorded; now re-read the whole history it is part of
            # so the PEV's one summary and one task reflect it.
            from src.services.pev_contact_history import refresh_pev_summary

            await refresh_pev_summary(db, pev_response.pev_request_id)
            logger.info(
                "email_task_captured_pev_reply",
                to_address=to_address,
                pev_request_id=pev_response.pev_request_id,
                pev_response_id=pev_response.id,
                global_inbox=on_global_compliance_inbox,
            )
            return ComplianceReplyOutcome(
                pev_response_id=pev_response.id,
                on_global_compliance_inbox=on_global_compliance_inbox,
            )

    if match is not None and match.kind == "insurance":
        insurance_response = await insurance_notification_service.record_inbound_reply(
            db, match.record_id, **reply
        )
        if insurance_response is not None:
            logger.info(
                "email_task_captured_insurance_reply",
                to_address=to_address,
                insurance_notification_id=insurance_response.insurance_notification_id,
                insurance_response_id=insurance_response.id,
                global_inbox=on_global_compliance_inbox,
            )
            return ComplianceReplyOutcome(
                insurance_response_id=insurance_response.id,
                on_global_compliance_inbox=on_global_compliance_inbox,
            )

    if on_global_compliance_inbox:
        logger.warning(
            "email_dropped_uncorrelated_compliance_reply",
            to_address=to_address,
            from_address=payload.get("from_address"),
            subject=payload.get("subject"),
            message_id=payload.get("message_id"),
            thread_id=payload.get("thread_id"),
            in_reply_to=payload.get("in_reply_to"),
        )

    return ComplianceReplyOutcome(on_global_compliance_inbox=on_global_compliance_inbox)
