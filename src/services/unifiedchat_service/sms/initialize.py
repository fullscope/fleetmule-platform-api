"""Twilio SMS webhook registration.

Points ``phone_number``'s ``sms_url`` at the platform's inbound-SMS
endpoint. Idempotent; failures caught here.
"""

from __future__ import annotations

import asyncio

import structlog
from twilio.rest import Client as TwilioClient

logger = structlog.get_logger(__name__)

_TWILIO_SMS_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/sms"
_TWILIO_SMS_STATUS_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/sms/status"


def _build_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


def sms_status_callback_url(base_url: str | None) -> str | None:
    """Where Twilio reports an outbound message's delivery, or None.

    Built from the same ``API_BASE_URL`` the inbound webhook is registered
    with; without one there is no public address to report to.
    """
    if not base_url:
        return None
    return _build_url(base_url, _TWILIO_SMS_STATUS_WEBHOOK_PATH)


async def register_sms_webhook(
    client: TwilioClient,
    phone_number: str,
    base_url: str,
) -> None:
    url = _build_url(base_url, _TWILIO_SMS_WEBHOOK_PATH)

    def _sync_register() -> None:
        matches = client.incoming_phone_numbers.list(phone_number=phone_number, limit=1)
        if not matches:
            logger.warning(
                "twilio_sms_webhook_phone_not_found",
                phone_number=phone_number,
            )
            return
        number = matches[0]
        if number.sms_url == url and (number.sms_method or "POST") == "POST":
            logger.info(
                "twilio_sms_webhook_exists",
                phone_sid=number.sid,
                url=url,
            )
            return
        updated = client.incoming_phone_numbers(number.sid).update(
            sms_url=url, sms_method="POST"
        )
        logger.info(
            "twilio_sms_webhook_registered",
            phone_sid=updated.sid,
            url=url,
            previous_url=number.sms_url or None,
        )

    try:
        await asyncio.to_thread(_sync_register)
    except Exception as exc:
        logger.warning(
            "twilio_sms_webhook_registration_failed",
            error=str(exc),
            url=url,
        )
