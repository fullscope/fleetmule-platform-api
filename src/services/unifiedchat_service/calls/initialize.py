"""Twilio Voice webhook registration & provisioning.

Two entry points share the same Twilio flow (find-or-create TwiML App →
assign to a phone number):

- ``register_call_webhook(...)`` — raw function used by the startup
  orchestrator for the platform's primary phone number (read from
  settings, no DB inbox row yet).
- ``provision_voice_for_inbox(...)`` — high-level helper used by the
  ``/uc_inboxes`` admin endpoint. Takes a ``UcInbox`` row, derives the
  right friendly name and phone number from it, provisions Twilio, and
  saves the resolved ``twiml_app_sid`` back to the row.

Friendly names are deterministic per tenant so re-runs resolve the same
Twilio TwiML App even if the SID was lost:

- Primary inbox → ``Fleetmule Platform Voice``
- Custom inbox  → ``Fleetmule Carrier <carrier_id> Voice``

All operations are idempotent. Failures are caught and logged.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.rest import Client as TwilioClient

from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client,
)
from src.settings import Settings

logger = structlog.get_logger(__name__)

# Webhook paths — must match router mounts in src/api/v1/api.py.
_TWILIO_VOICE_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/calls/voice"
_TWILIO_VOICE_STATUS_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/calls/status"

PRIMARY_FRIENDLY_NAME = "Fleetmule Platform Voice"


def carrier_friendly_name(carrier_id: int) -> str:
    return f"Fleetmule Carrier {carrier_id} Voice"


def _build_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


async def register_call_webhook(
    client: TwilioClient,
    base_url: str,
    phone_number: str,
    friendly_name: str,
    known_twiml_app_sid: str | None = None,
) -> str | None:
    """Ensure a TwiML App exists and is assigned to ``phone_number``.

    Args:
        client: Authenticated Twilio REST client.
        base_url: Publicly reachable API base URL.
        phone_number: E.164-formatted number owned by the Twilio account.
        friendly_name: Stable name used to re-find the app across runs.
        known_twiml_app_sid: Prior-resolved SID (inbox column) used as the
            first lookup key before falling back to find-by-name.

    Returns:
        The resolved TwiML App SID, or ``None`` on failure.
    """
    voice_url = _build_url(base_url, _TWILIO_VOICE_WEBHOOK_PATH)
    status_url = _build_url(base_url, _TWILIO_VOICE_STATUS_WEBHOOK_PATH)

    def _sync_provision() -> str | None:
        app_sid = _ensure_twiml_app(
            client, voice_url, status_url, friendly_name, known_twiml_app_sid
        )
        if not app_sid:
            return None
        _assign_twiml_app_to_number(client, phone_number, app_sid)
        return app_sid

    try:
        return await asyncio.to_thread(_sync_provision)
    except Exception as exc:
        logger.warning(
            "twilio_voice_provision_failed",
            error=str(exc),
            friendly_name=friendly_name,
            phone_number=phone_number,
        )
        return None


async def provision_voice_for_inbox(
    db: AsyncSession,
    inbox: UcInbox,
    settings: Settings,
    base_url: str,
) -> None:
    """Provision a TwiML App for ``inbox`` and persist the resolved SID.

    Skips (with a log) when the inbox is not voice-capable:
      - no phone_number, or
      - type=custom without a carrier_id (can't derive a friendly name).

    Idempotent: re-running with the same inbox state is a no-op on Twilio.
    """
    if not inbox.phone_number:
        logger.info(
            "inbox_voice_provision_skipped",
            reason="no phone_number",
            inbox_id=inbox.id,
        )
        return

    if inbox.type == UcInboxType.primary:
        friendly_name = PRIMARY_FRIENDLY_NAME
    elif inbox.carrier_id is not None:
        friendly_name = carrier_friendly_name(inbox.carrier_id)
    else:
        logger.warning(
            "inbox_voice_provision_skipped",
            reason="custom inbox has no carrier_id",
            inbox_id=inbox.id,
        )
        return

    client = build_twilio_client(settings)
    if client is None:
        logger.info(
            "inbox_voice_provision_skipped",
            reason="twilio credentials not set",
            inbox_id=inbox.id,
        )
        return

    sid = await register_call_webhook(
        client=client,
        base_url=base_url,
        phone_number=inbox.phone_number,
        friendly_name=friendly_name,
        known_twiml_app_sid=inbox.twiml_app_sid,
    )
    if sid and sid != inbox.twiml_app_sid:
        inbox.twiml_app_sid = sid
        await inbox.save(db)
        logger.info(
            "inbox_voice_provisioned",
            inbox_id=inbox.id,
            twiml_app_sid=sid,
        )


def _ensure_twiml_app(
    client,
    voice_url: str,
    status_url: str,
    friendly_name: str,
    known_sid: str | None,
) -> str | None:
    """Find or create the TwiML App for ``friendly_name`` and sync its URLs.

    Resolution order:
      1. If ``known_sid`` is provided, fetch by SID.
      2. Else, list applications and match by friendly name.
      3. Else, create a new application.
    """
    app = None
    if known_sid:
        try:
            app = client.applications(known_sid).fetch()
        except Exception as exc:
            logger.warning(
                "twilio_twiml_app_fetch_failed",
                twiml_app_sid=known_sid,
                error=str(exc),
            )
            app = None

    if app is None:
        for candidate in client.applications.list(
            friendly_name=friendly_name, limit=20
        ):
            if candidate.friendly_name == friendly_name:
                app = candidate
                break

    if app is None:
        created = client.applications.create(
            friendly_name=friendly_name,
            voice_url=voice_url,
            voice_method="POST",
            status_callback=status_url,
            status_callback_method="POST",
        )
        logger.info(
            "twilio_twiml_app_created",
            twiml_app_sid=created.sid,
            friendly_name=friendly_name,
            voice_url=voice_url,
            status_url=status_url,
        )
        return created.sid

    voice_matches = (
        app.voice_url == voice_url and (app.voice_method or "POST") == "POST"
    )
    status_matches = (
        app.status_callback == status_url
        and (app.status_callback_method or "POST") == "POST"
    )
    if voice_matches and status_matches:
        logger.info(
            "twilio_twiml_app_exists",
            twiml_app_sid=app.sid,
            friendly_name=friendly_name,
        )
        return app.sid

    updated = client.applications(app.sid).update(
        voice_url=voice_url,
        voice_method="POST",
        status_callback=status_url,
        status_callback_method="POST",
    )
    logger.info(
        "twilio_twiml_app_updated",
        twiml_app_sid=updated.sid,
        friendly_name=friendly_name,
        previous_voice_url=app.voice_url or None,
        previous_status_url=app.status_callback or None,
    )
    return updated.sid


def _assign_twiml_app_to_number(client, from_number: str, app_sid: str) -> None:
    """Assign the TwiML App to the phone number's voice configuration.

    Clears any direct voice_url / status_callback left over from the old
    per-number webhook pattern so the TwiML App is the single source of truth.
    """
    matches = client.incoming_phone_numbers.list(phone_number=from_number, limit=1)
    if not matches:
        logger.warning(
            "twilio_voice_phone_not_found",
            phone_number=from_number,
        )
        return
    number = matches[0]

    already_assigned = number.voice_application_sid == app_sid
    no_stale_url = not number.voice_url and not number.status_callback
    if already_assigned and no_stale_url:
        logger.info(
            "twilio_phone_twiml_app_assigned",
            phone_sid=number.sid,
            twiml_app_sid=app_sid,
        )
        return

    updated = client.incoming_phone_numbers(number.sid).update(
        voice_application_sid=app_sid,
        voice_url="",
        status_callback="",
    )
    logger.info(
        "twilio_phone_twiml_app_registered",
        phone_sid=updated.sid,
        twiml_app_sid=app_sid,
        previous_voice_application_sid=number.voice_application_sid or None,
        previous_voice_url=number.voice_url or None,
        previous_status_url=number.status_callback or None,
    )
