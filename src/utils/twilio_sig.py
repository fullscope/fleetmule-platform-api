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
    return validator.validate(url, form, signature)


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
    from src.services.unifiedchat_service.inbox_channels import get_phone_credentials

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
        return get_phone_credentials(inbox)["twilio_auth_token"] or None
    return None
