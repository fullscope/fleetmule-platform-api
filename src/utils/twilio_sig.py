"""Shared Twilio webhook signature verification."""

from __future__ import annotations

import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.request_validator import RequestValidator

from src.settings.settings import get_settings

logger = structlog.get_logger(__name__)


def validate_twilio_signature(
    url: str,
    form: dict[str, str],
    signature: str | None,
    token: str | None = None,
    body: str | None = None,
) -> bool:
    """Verify Twilio webhook signature using the Auth Token.

    Args:
        url: Full request URL Twilio posted to.
        form: Decoded form payload.
        signature: Value of the ``X-Twilio-Signature`` header.
        token: Auth token to validate against. When ``None``, falls back
            to the platform settings token. Pass the carrier's auth
            token for custom-inbox webhooks; their signatures are
            generated with the carrier's account, not the platform's.
        body: Raw request body string. Required for JSON-bodied webhooks
            (Voice Intelligence) where Twilio appends ``bodySHA256`` to
            the URL and signs URL+empty-params; the validator hashes
            ``body`` and compares against that query parameter. Leave
            ``None`` for form-encoded webhooks.

    Returns True when signature is valid or when validation is disabled
    (no auth token configured -- development mode).
    """
    if token is None:
        token = get_settings().unifiedchat.twilio.auth_token.get_secret_value()
    if not token:
        return True
    if not signature:
        return False
    validator = RequestValidator(token)
    # ``RequestValidator.validate`` accepts either a dict (form-encoded path)
    # or a string (JSON path: it spots ``bodySHA256`` in the URL query and
    # hashes the body). Pass whichever one we got.
    return validator.validate(url, body if body is not None else form, signature)


async def resolve_inbox_auth_token(
    db: AsyncSession, payload: dict[str, str]
) -> str | None:
    """Return the auth token of the inbox the webhook payload is for.

    Looks up the ``UcInbox`` row whose ``phone_number`` matches one of
    the phone-number fields Twilio includes in webhook payloads (``To``,
    ``Called``, ``From`` — different webhooks expose different ones).

    - Custom inbox match → returns the carrier's decrypted auth token.
      (Empty string if the operator hasn't set one yet — caller will
      fall back to the platform token.)
    - Primary inbox match (or no match) → returns ``None`` so the
      caller falls through to the platform settings token.
    """
    candidates: list[str] = []
    for field in ("To", "Called", "From"):
        value = payload.get(field)
        if value:
            candidates.append(value)
            try:
                candidates.append(BaseSmsService.format_phone_number(value))
            except Exception:
                logger.debug("phone_format_fallback", exc_info=True)

    seen: set[str] = set()
    for number in candidates:
        if number in seen:
            continue
        seen.add(number)
        result = await db.exec(select(UcInbox).where(UcInbox.phone_number == number))
        inbox = result.first()
        if not inbox or inbox.type == UcInboxType.primary:
            continue
        return _inbox_auth_token(inbox)
    return None


def _inbox_auth_token(inbox: UcInbox) -> str | None:
    """The token Twilio signs ``inbox``'s webhooks with; ``None`` = platform's."""
    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

    if inbox.type == UcInboxType.primary:
        return None
    return get_phone_credentials(inbox)["twilio_auth_token"] or None


async def sms_sender_auth_token(db: AsyncSession, record_inbox: UcInbox) -> str | None:
    """The token Twilio signs reports about an SMS recorded on ``record_inbox``.

    The SMS went out through the inbox's transport (the platform's account
    when it uses the system default), and Twilio signs its status callbacks
    with that account's token — ``None`` meaning the platform's, as in
    :func:`resolve_inbox_auth_token`. Raises ``HTTPException`` when the
    inbox's transport cannot be resolved.
    """
    from src.services.unifiedchat_service.inbox_resolver import (
        resolve_transport_inbox,
    )

    transport = await resolve_transport_inbox(db, record_inbox, "sms")
    return _inbox_auth_token(transport)


async def resolve_voice_intelligence_auth_token(
    db: AsyncSession, payload: dict[str, str]
) -> str | None:
    """Return the auth token of the inbox that owns the VI ``ServiceSid``.

    Voice Intelligence completion callbacks don't carry phone-number fields
    (only ``ServiceSid``, ``TranscriptSid``, ``CustomerKey``), so the
    standard phone-based resolver doesn't apply. Each inbox has a VI
    service provisioned on its owning Twilio account and the resolved SID
    is persisted on ``additional_attributes.voice_intelligence_service_sid``;
    we reverse-look-up by that.

    - Custom inbox match → returns the carrier's decrypted auth token
      (empty string if not set; caller falls back to the platform token).
    - Primary inbox match (or no match) → returns ``None`` so the caller
      falls through to the platform settings token.
    """
    from sqlalchemy import cast
    from sqlalchemy.dialects.postgresql import JSONB

    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

    service_sid = payload.get("ServiceSid") or payload.get("service_sid")
    if not service_sid:
        return None

    try:
        stmt = select(UcInbox).where(
            cast(UcInbox.additional_attributes, JSONB)[
                "voice_intelligence_service_sid"
            ].astext
            == service_sid
        )
        result = await db.exec(stmt)
        inbox = result.first()
    except Exception:
        # SQLite (tests) doesn't support JSONB cast — fall through to platform.
        logger.debug(
            "voice_intelligence_jsonb_lookup_unsupported",
            service_sid=service_sid,
        )
        return None

    if not inbox or inbox.type == UcInboxType.primary:
        return None
    return get_phone_credentials(inbox)["twilio_auth_token"] or None
