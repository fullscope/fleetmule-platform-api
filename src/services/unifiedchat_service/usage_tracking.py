"""UnifiedChat usage tracking — decide what to bill the platform for and persist
the corresponding ``usage_records`` row.

Tracking rules (from product spec):

- **Email incoming** is always tracked when there's a carrier to bill, because
  inbound mail flows through the platform's AgentMail forwarding regardless of
  whether the carrier configured their own SMTP.
- **Email outgoing** is tracked only when the platform delivered the message
  (AgentMail). When a custom inbox has its own SMTP configured, the carrier's
  server delivered the email — no platform cost, no record.
- **SMS / Call (incoming + outgoing) and call transcription** are tracked only
  when the transport ran on the platform's Twilio account. A custom inbox with
  its own Twilio credentials is billed by Twilio directly, so we skip tracking.
- **Call summary tokens** are always tracked: the Gemini-based summarisation
  runs on the platform's Google API key regardless of Twilio configuration.

The duration-based categories (``uc_call_*``) store seconds in the ``credits``
column of ``usage_records``; the count-based ones rely on the row count.
"""

from __future__ import annotations

from decimal import Decimal

import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.services.usage import compute_credits, record_usage
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.providers import (
    has_phone_config,
    sends_from_own_mailbox,
)
from src.services.unifiedchat_service.usage_categories import (
    CATEGORY_UC_AUTOPILOT_TRIAGE,
    CATEGORY_UC_CALL_INCOMING,
    CATEGORY_UC_CALL_OUTGOING,
    CATEGORY_UC_CALL_SUMMARY,
    CATEGORY_UC_CALL_TRANSCRIPTION,
    CATEGORY_UC_CONVERSATION_ANALYSIS,
    CATEGORY_UC_EMAIL_INCOMING,
    CATEGORY_UC_EMAIL_OUTGOING,
    CATEGORY_UC_SMS_INCOMING,
    CATEGORY_UC_SMS_OUTGOING,
    SOURCE_UC,
)

logger = structlog.get_logger(__name__)


def _platform_handles_email_outgoing(transport_inbox: UcInbox) -> bool:
    """True when an outbound email goes through AgentMail (platform).

    The complement of the carrier sending from their own mailbox — which covers
    a configured SMTP server *and* a Gmail/Outlook account connected by consent,
    neither of which the platform pays to deliver.
    """
    if transport_inbox.type == UcInboxType.primary:
        return True
    return not sends_from_own_mailbox(transport_inbox)


def _platform_handles_phone(transport_inbox: UcInbox) -> bool:
    """True when SMS/calls flow through the platform's Twilio account."""
    if transport_inbox.type == UcInboxType.primary:
        return True
    return not has_phone_config(transport_inbox)


async def track_email_incoming(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    inbox_id: int | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record one inbound email against the carrier's UC usage."""
    if carrier_id is None:
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_EMAIL_INCOMING,
        source=SOURCE_UC,
        input_tokens=0,
        output_tokens=0,
        metadata={"inbox_id": inbox_id, "message_id": message_id},
    )


async def track_email_outgoing(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    transport_inbox: UcInbox,
    inbox_id: int | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record one outbound email — only when the platform delivered it."""
    if carrier_id is None:
        return
    if not _platform_handles_email_outgoing(transport_inbox):
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_EMAIL_OUTGOING,
        source=SOURCE_UC,
        input_tokens=0,
        output_tokens=0,
        metadata={"inbox_id": inbox_id, "message_id": message_id},
    )


async def track_sms_incoming(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    transport_inbox: UcInbox,
    inbox_id: int | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    if carrier_id is None:
        return
    if not _platform_handles_phone(transport_inbox):
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_SMS_INCOMING,
        source=SOURCE_UC,
        input_tokens=0,
        output_tokens=0,
        metadata={"inbox_id": inbox_id, "message_id": message_id},
    )


async def track_sms_outgoing(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    transport_inbox: UcInbox,
    inbox_id: int | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    if carrier_id is None:
        return
    if not _platform_handles_phone(transport_inbox):
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_SMS_OUTGOING,
        source=SOURCE_UC,
        input_tokens=0,
        output_tokens=0,
        metadata={"inbox_id": inbox_id, "message_id": message_id},
    )


async def track_call_completed(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    transport_inbox: UcInbox,
    direction: str,
    duration_seconds: int,
    inbox_id: int | None,
    call_sid: str | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record a completed call's duration against UC usage.

    ``duration_seconds`` is stored in the ``credits`` column so monthly
    totals can be reported as minutes by dividing by 60. ``direction`` must
    be ``"incoming"`` or ``"outgoing"``.
    """
    if carrier_id is None or duration_seconds <= 0:
        return
    if not _platform_handles_phone(transport_inbox):
        return
    if direction == "outgoing":
        category = CATEGORY_UC_CALL_OUTGOING
    elif direction == "incoming":
        category = CATEGORY_UC_CALL_INCOMING
    else:
        logger.warning("uc_call_track_unknown_direction", direction=direction)
        return
    # Stash duration_seconds in credits via input_tokens; compute_credits is
    # ``(input + output*3) // 100`` so feed scaled inputs to land exactly on
    # the duration value: 100 * seconds → credits = seconds.
    await _record_seconds(
        db,
        carrier_id=carrier_id,
        category=category,
        seconds=duration_seconds,
        user_id=user_id,
        metadata={
            "inbox_id": inbox_id,
            "message_id": message_id,
            "call_sid": call_sid,
            "direction": direction,
        },
    )


async def track_call_transcription(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    transport_inbox: UcInbox,
    duration_seconds: int,
    inbox_id: int | None,
    call_sid: str | None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record the transcription duration when the platform paid for it."""
    if carrier_id is None or duration_seconds <= 0:
        return
    if not _platform_handles_phone(transport_inbox):
        return
    await _record_seconds(
        db,
        carrier_id=carrier_id,
        category=CATEGORY_UC_CALL_TRANSCRIPTION,
        seconds=duration_seconds,
        user_id=user_id,
        metadata={
            "inbox_id": inbox_id,
            "message_id": message_id,
            "call_sid": call_sid,
        },
    )


async def track_call_summary_tokens(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    input_tokens: int,
    output_tokens: int,
    inbox_id: int | None,
    call_sid: str | None,
    model_spec: str | None = None,
    cost_usd: Decimal | None = None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record AI-summary tokens. Always tracked regardless of inbox config."""
    if carrier_id is None:
        return
    if input_tokens <= 0 and output_tokens <= 0:
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_CALL_SUMMARY,
        source=SOURCE_UC,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_spec=model_spec,
        cost_usd=cost_usd,
        metadata={
            "inbox_id": inbox_id,
            "message_id": message_id,
            "call_sid": call_sid,
        },
    )


async def track_conversation_analysis_tokens(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    input_tokens: int,
    output_tokens: int,
    inbox_id: int | None,
    conversation_id: int | None,
    driver_id: int | None,
    model_spec: str | None = None,
    cost_usd: Decimal | None = None,
    user_id: int | None = None,
    message_id: int | None = None,
) -> None:
    """Record the conversation-analysis bot's LLM tokens (one combined
    summary + task-creation call). Always tracked regardless of inbox config."""
    if carrier_id is None:
        return
    if input_tokens <= 0 and output_tokens <= 0:
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_CONVERSATION_ANALYSIS,
        source=SOURCE_UC,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_spec=model_spec,
        cost_usd=cost_usd,
        metadata={
            "inbox_id": inbox_id,
            "conversation_id": conversation_id,
            "driver_id": driver_id,
            "message_id": message_id,
        },
    )


async def track_autopilot_triage_tokens(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    input_tokens: int,
    output_tokens: int,
    inbox_id: int | None,
    conversation_id: int | None,
    message_id: int | None,
    model_spec: str | None = None,
    cost_usd: Decimal | None = None,
    user_id: int | None = None,
) -> None:
    """Record the autopilot classifier's LLM tokens for one message.

    One Gemini request per inbound message, so one token-weighted record per
    message. Tracked separately from ``uc_conversation_analysis`` because they
    are different products with different cost profiles — analysis runs once per
    debounced conversation burst, triage runs on every message — and a carrier
    reviewing its bill needs to be able to tell them apart.
    """
    if carrier_id is None:
        return
    if input_tokens <= 0 and output_tokens <= 0:
        return
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=CATEGORY_UC_AUTOPILOT_TRIAGE,
        source=SOURCE_UC,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_spec=model_spec,
        cost_usd=cost_usd,
        metadata={
            "inbox_id": inbox_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
        },
    )


async def _record_seconds(
    db: AsyncSession,
    *,
    carrier_id: int,
    category: str,
    seconds: int,
    user_id: int | None,
    metadata: dict,
) -> None:
    """Persist a duration row whose ``credits`` column equals ``seconds``.

    ``compute_credits`` divides the weighted token total by 100, so passing
    ``input_tokens = seconds * 100`` lands ``credits = seconds`` exactly
    while keeping the existing token columns plausible (``output_tokens=0``).
    Persisting seconds in ``credits`` lets the summary endpoint sum durations
    cheaply with the same SQL it uses for the other categories.
    """
    weighted_input = seconds * 100
    credits = compute_credits(weighted_input, 0)
    if credits != seconds:
        # Defensive — keep behaviour aligned with the documented contract.
        logger.warning(
            "uc_seconds_credit_mismatch",
            category=category,
            seconds=seconds,
            credits=credits,
        )
    await record_usage(
        db,
        carrier_id=carrier_id,
        user_id=user_id,
        category=category,
        source=SOURCE_UC,
        input_tokens=weighted_input,
        output_tokens=0,
        metadata=metadata,
    )


__all__ = [
    "track_autopilot_triage_tokens",
    "track_call_completed",
    "track_call_summary_tokens",
    "track_call_transcription",
    "track_conversation_analysis_tokens",
    "track_email_incoming",
    "track_email_outgoing",
    "track_sms_incoming",
    "track_sms_outgoing",
]
