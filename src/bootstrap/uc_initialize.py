"""Bootstrap the UnifiedChat platform at startup.

Runs at app lifespan startup and does two things, in order:

1. Registers all third-party inbound webhooks (AgentMail email, Telegram,
   Twilio SMS, Twilio Voice) so each provider POSTs events to this API.
2. Upserts the platform's single **primary inbox** (``type=primary``,
   ``carrier_id=NULL``) with fields derived from ``Settings`` plus the
   resolved Twilio TwiML App SID from step 1.

The TwiML App SID is created programmatically by the voice registrar on
first boot and cannot live in ``.env``, so the primary inbox is its
durable home. On subsequent boots the existing SID is fed back in so the
registrar just verifies/updates the app in place.

All registration failures are caught and logged as warnings — a broken
third-party integration does not block the whole API from starting.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.db.session import async_session_factory

from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client,
)
from src.services.unifiedchat_service.calls.initialize import (
    PRIMARY_FRIENDLY_NAME,
    register_call_webhook,
)
from src.services.unifiedchat_service.email.initialize import (
    register_agentmail_webhook,
)
from src.services.unifiedchat_service.inbox_resolver import (
    load_primary_inbox,
    upsert_primary_inbox,
)
from src.services.unifiedchat_service.sms.initialize import register_sms_webhook
from src.settings import get_settings

logger = structlog.get_logger(__name__)


async def uc_initialize() -> None:
    """Register third-party webhooks and upsert the primary inbox.

    Safe to call on every startup. Skips silently when ``API_BASE_URL`` is
    not configured — local dev without a public tunnel cannot receive
    inbound events anyway, and registration would fail.
    """
    settings = get_settings()
    base_url = settings.API_BASE_URL
    if not base_url:
        logger.info("uc_initialize_skipped", reason="API_BASE_URL not set")
        return

    async with async_session_factory() as db:
        existing = await load_primary_inbox(db)

    # Build a single Twilio client shared by the SMS and voice registrars.
    # ``None`` means credentials are missing — skip both Twilio channels.
    twilio_client = build_twilio_client(settings)
    phone_number = settings.unifiedchat.twilio.phone_number
    known_twiml_app_sid = existing.twiml_app_sid if existing else None

    twilio_tasks: list = []
    if twilio_client is not None and phone_number:
        twilio_tasks = [
            register_sms_webhook(twilio_client, phone_number, base_url),
            register_call_webhook(
                client=twilio_client,
                base_url=base_url,
                phone_number=phone_number,
                friendly_name=PRIMARY_FRIENDLY_NAME,
                known_twiml_app_sid=known_twiml_app_sid,
            ),
        ]
    else:
        logger.info(
            "twilio_registration_skipped",
            reason="credentials or phone_number not set",
        )

    results = await asyncio.gather(
        register_agentmail_webhook(settings, base_url),
        # Telegram webhook registration disabled — aiogram long-polling bot
        # uses the same token and Telegram only allows one delivery mode per token.
        # register_telegram_webhook(settings, base_url),
        *twilio_tasks,
        return_exceptions=True,
    )
    # Voice registrar is the last Twilio task when present; returns SID or None.
    voice_result = results[-1] if twilio_tasks else None
    twiml_app_sid = voice_result if isinstance(voice_result, str) else None

    # Persist the resolved SID on the primary inbox. This is the single
    # source of truth for voice-token minting and outbound-call initiation —
    # ``settings.TWILIO_TWIML_APP_SID`` no longer exists because a single
    # global SID can't support multi-tenant carrier inboxes.
    async with async_session_factory() as db:
        await upsert_primary_inbox(
            db,
            phone_number=settings.unifiedchat.twilio.phone_number or None,
            twiml_app_sid=twiml_app_sid,
            email=settings.unifiedchat.agentmail.inboxes or None,
        )
