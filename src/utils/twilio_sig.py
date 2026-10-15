"""Shared Twilio webhook signature verification."""

from __future__ import annotations

import structlog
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


def _inbox_token(inbox: UcInbox | None) -> str | None:
    """A custom inbox's own auth token; ``None`` means the platform token.

    ``None`` for no inbox, the primary inbox, or a custom inbox with no token
    of its own (it sends through the platform account).
    """
    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

    if inbox is None or inbox.type == UcInboxType.primary:
        return None
    return get_phone_credentials(inbox)["twilio_auth_token"] or None


async def resolve_inbox_auth_token(
    db: AsyncSession, payload: dict[str, str], *, number_field: str
) -> str | None:
    """Return the auth token of the inbox whose number is in *number_field*.

    *number_field* is the one field the route's processing routes the event
    by (``To`` for an inbound message or call). Only that field is read: a
    token chosen from any number in the payload let a carrier sign with its
    own inbox's token — ``From`` set to its number — an event addressed
    ``To`` the primary inbox, which processing then delivered there.

    - Custom inbox match → the carrier's decrypted auth token.
    - Primary inbox, no match, or no token of its own → ``None``, so the
      caller validates against the platform settings token.
    """
    from src.services.unifiedchat_service.inbox_resolver import (
        find_inbox_by_phone_number,
    )

    inbox = await find_inbox_by_phone_number(db, payload.get(number_field))
    return _inbox_token(inbox)


async def resolve_operator_auth_token(db: AsyncSession, from_field: str) -> str | None:
    """Return the auth token for a browser-SDK leg from ``client:<identity>``.

    The operator's Voice SDK token is minted with the credentials of the
    *transport* inbox of the inbox the identity names
    (``operator-{user}-{inbox}-{hex}``), so Twilio signs the leg's webhooks
    with that account's token. A legacy identity without an inbox, or one
    naming no inbox, resolves to the platform token.
    """
    from fastapi import HTTPException

    from src.services.unifiedchat_service.calls.operator_identity import (
        inbox_id_from_identity,
    )
    from src.services.unifiedchat_service.inbox_resolver import (
        resolve_transport_inbox,
    )

    inbox_id = inbox_id_from_identity(from_field.removeprefix("client:"))
    inbox = await UcInbox.find(db, inbox_id) if inbox_id else None
    if inbox is None:
        return None
    try:
        transport = await resolve_transport_inbox(db, inbox, "phone")
    except HTTPException:
        return None  # no primary inbox provisioned: the platform token
    return _inbox_token(transport)


async def resolve_call_auth_token(db: AsyncSession, call_sid: str | None) -> str | None:
    """Return the auth token for a callback naming only its ``CallSid``.

    Recording status callbacks carry no phone fields, so the call's message
    (``source_id == CallSid``) names the inbox, and its transport inbox the
    account that placed or received the call.
    """
    from fastapi import HTTPException
    from fleetmule_core.models.uc_message import UcMessage

    from src.services.unifiedchat_service.inbox_resolver import (
        resolve_transport_inbox,
    )

    if not call_sid:
        return None
    result = await db.exec(
        select(UcMessage).where(UcMessage.source_id == call_sid).limit(1)
    )
    message = result.first()
    inbox = (
        await UcInbox.find(db, message.inbox_id)
        if message is not None and message.inbox_id
        else None
    )
    if inbox is None:
        return None
    try:
        transport = await resolve_transport_inbox(db, inbox, "phone")
    except HTTPException:
        return None
    return _inbox_token(transport)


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
    return _inbox_token(transport)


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

    return _inbox_token(inbox)
