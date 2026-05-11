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

from src.services.unifiedchat_service.calls.initialize import (
    primary_friendly_name,
    primary_voice_intelligence_friendly_name,
    primary_voice_intelligence_unique_name,
    register_call_webhook,
    register_voice_intelligence_service,
)
from src.services.unifiedchat_service.email.initialize import (
    register_agentmail_webhook,
)
from src.services.unifiedchat_service.inbox_resolver import (
    load_primary_inbox,
    upsert_primary_inbox,
)
from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client,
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

    env = settings.ENV

    async with async_session_factory() as db:
        existing = await load_primary_inbox(db)

    # Build a single Twilio client shared by the SMS and voice registrars.
    # ``None`` means credentials are missing — skip both Twilio channels.
    twilio_client = build_twilio_client(settings)
    phone_number = settings.unifiedchat.twilio.phone_number
    known_twiml_app_sid = existing.twiml_app_sid if existing else None
    known_vi_service_sid: str | None = (
        settings.unifiedchat.twilio.voice_intelligence_service_sid or None
    )
    if not known_vi_service_sid and existing is not None:
        known_vi_service_sid = (existing.additional_attributes or {}).get(
            "voice_intelligence_service_sid"
        )

    sms_task = None
    voice_task = None
    vi_task = None
    if twilio_client is not None and phone_number:
        sms_task = register_sms_webhook(twilio_client, phone_number, base_url)
        voice_task = register_call_webhook(
            client=twilio_client,
            base_url=base_url,
            phone_number=phone_number,
            friendly_name=primary_friendly_name(env),
            known_twiml_app_sid=known_twiml_app_sid,
        )
        vi_task = register_voice_intelligence_service(
            client=twilio_client,
            base_url=base_url,
            friendly_name=primary_voice_intelligence_friendly_name(env),
            unique_name=primary_voice_intelligence_unique_name(env),
            known_service_sid=known_vi_service_sid,
        )
    else:
        logger.info(
            "twilio_registration_skipped",
            reason="credentials or phone_number not set",
        )

    twilio_tasks = [t for t in (sms_task, voice_task, vi_task) if t is not None]

    results = await asyncio.gather(
        register_agentmail_webhook(settings, base_url),
        # Telegram webhook registration disabled — aiogram long-polling bot
        # uses the same token and Telegram only allows one delivery mode per token.
        # register_telegram_webhook(settings, base_url),
        *twilio_tasks,
        return_exceptions=True,
    )
    # Pull each Twilio result by name rather than positional index so adding
    # / removing tasks above doesn't silently mis-route SIDs.
    twilio_results = dict(
        zip(
            [
                name
                for name, t in (
                    ("sms", sms_task),
                    ("voice", voice_task),
                    ("vi", vi_task),
                )
                if t is not None
            ],
            results[1:],  # results[0] is the agentmail registration
            strict=True,
        )
    )
    voice_result = twilio_results.get("voice")
    vi_result = twilio_results.get("vi")
    twiml_app_sid = voice_result if isinstance(voice_result, str) else None
    voice_intelligence_service_sid = vi_result if isinstance(vi_result, str) else None

    # Persist the resolved SIDs on the primary inbox. The TwiML app SID
    # lives in its own column; the Voice Intelligence service SID rides
    # in ``additional_attributes`` to avoid a schema migration in
    # fleetmule-core.
    async with async_session_factory() as db:
        await upsert_primary_inbox(
            db,
            phone_number=settings.unifiedchat.twilio.phone_number or None,
            twiml_app_sid=twiml_app_sid,
            email=settings.unifiedchat.agentmail.inboxes or None,
            voice_intelligence_service_sid=voice_intelligence_service_sid,
        )
