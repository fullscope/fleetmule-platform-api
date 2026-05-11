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

For custom inboxes, provisioning runs against the **carrier's** Twilio
sub-account using the credentials stored encrypted on the inbox's phone
channel config. The platform's settings-level Twilio credentials are
only used for the primary inbox.

Both voice and SMS webhooks are registered in the same call so the
operator only needs to save the inbox once to wire up both surfaces.

All operations are idempotent. Failures are caught and logged.
"""

from __future__ import annotations

import asyncio

import structlog
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from sqlmodel.ext.asyncio.session import AsyncSession
from twilio.rest import Client as TwilioClient

from src.services.unifiedchat_service.inbox_channels import get_phone_credentials
from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client,
)
from src.services.unifiedchat_service.sms.initialize import register_sms_webhook
from src.settings import Settings

# Mirrors twilio_provider._PLACEHOLDER_VALUES — kept local to avoid an
# underscore-private import; semantically the same set.
_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}

logger = structlog.get_logger(__name__)

# Webhook paths — must match router mounts in src/api/v1/api.py.
_TWILIO_VOICE_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/calls/voice"
_TWILIO_VOICE_STATUS_WEBHOOK_PATH = "/api/v1/unifiedchat/webhooks/calls/status"
_TWILIO_VI_TRANSCRIPT_WEBHOOK_PATH = (
    "/api/v1/unifiedchat/webhooks/calls/voice/transcript-completed"
)

PRIMARY_FRIENDLY_NAME = "Fleetmule Platform Voice"
PRIMARY_VOICE_INTELLIGENCE_FRIENDLY_NAME = "Fleetmule Platform Voice Intelligence"
# unique_name is mandatory on Voice Intelligence services and must be stable
# so re-runs resolve the same service even if the SID was lost.
PRIMARY_VOICE_INTELLIGENCE_UNIQUE_NAME = "fleetmule-platform-voice-intelligence"


def _env_friendly_suffix(env: str) -> str:
    # Scopes Twilio resource names so non-prod runs (with prod creds) carve
    # out their own TwiML App / VI service instead of overwriting the prod
    # one's webhook URLs.
    return "" if env == "prod" else f" ({env})"


def _env_unique_suffix(env: str) -> str:
    return "" if env == "prod" else f"-{env}"


def primary_friendly_name(env: str) -> str:
    return f"{PRIMARY_FRIENDLY_NAME}{_env_friendly_suffix(env)}"


def primary_voice_intelligence_friendly_name(env: str) -> str:
    return f"{PRIMARY_VOICE_INTELLIGENCE_FRIENDLY_NAME}{_env_friendly_suffix(env)}"


def primary_voice_intelligence_unique_name(env: str) -> str:
    return f"{PRIMARY_VOICE_INTELLIGENCE_UNIQUE_NAME}{_env_unique_suffix(env)}"


def carrier_voice_intelligence_friendly_name(carrier_id: int, env: str) -> str:
    return f"Fleetmule Carrier {carrier_id} Voice Intelligence{_env_friendly_suffix(env)}"


def carrier_voice_intelligence_unique_name(carrier_id: int, env: str) -> str:
    return f"fleetmule-carrier-{carrier_id}-voice-intelligence{_env_unique_suffix(env)}"


def carrier_friendly_name(carrier_id: int, env: str) -> str:
    return f"Fleetmule Carrier {carrier_id} Voice{_env_friendly_suffix(env)}"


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


async def register_voice_intelligence_service(
    client: TwilioClient,
    base_url: str,
    friendly_name: str = PRIMARY_VOICE_INTELLIGENCE_FRIENDLY_NAME,
    unique_name: str = PRIMARY_VOICE_INTELLIGENCE_UNIQUE_NAME,
    known_service_sid: str | None = None,
) -> str | None:
    """Find-or-create a Twilio Voice Intelligence service and sync its webhook.

    Voice Intelligence services own the speech-recognition pipeline and the
    completion webhook URL. We provision one per Twilio account at startup
    so transcripts can be created without Console wiring. Idempotent —
    re-runs no-op when the resolved service already points at the right
    webhook URL.

    Args:
        client: Authenticated Twilio REST client.
        base_url: Publicly reachable API base URL.
        friendly_name: Human-readable label (shown in Twilio Console).
        unique_name: Stable account-scoped unique key used to re-find the
            service across runs when the SID is lost.
        known_service_sid: Prior-resolved SID used as the first lookup key
            before falling back to find-by-unique-name.

    Returns:
        The resolved Voice Intelligence service SID, or ``None`` on failure.
    """
    webhook_url = _build_url(base_url, _TWILIO_VI_TRANSCRIPT_WEBHOOK_PATH)

    def _sync_provision() -> str | None:
        return _ensure_voice_intelligence_service(
            client, webhook_url, friendly_name, unique_name, known_service_sid
        )

    try:
        return await asyncio.to_thread(_sync_provision)
    except Exception as exc:
        logger.warning(
            "twilio_voice_intelligence_provision_failed",
            error=str(exc),
            friendly_name=friendly_name,
        )
        return None


def _ensure_voice_intelligence_service(
    client,
    webhook_url: str,
    friendly_name: str,
    unique_name: str,
    known_sid: str | None,
) -> str | None:
    """Find or create the VI service for ``unique_name`` and sync the webhook.

    Resolution order:
      1. If ``known_sid`` is provided, fetch by SID.
      2. Else, list services and match by ``unique_name``.
      3. Else, create a new service.
    """
    services_resource = client.intelligence.v2.services

    service = None
    if known_sid:
        try:
            service = services_resource(known_sid).fetch()
        except Exception as exc:
            logger.warning(
                "twilio_voice_intelligence_fetch_failed",
                service_sid=known_sid,
                error=str(exc),
            )
            service = None
        # Same defense as TwiML App lookup: a stale stored SID may point at a
        # service from another env. Reject if the unique_name doesn't match.
        if (
            service is not None
            and getattr(service, "unique_name", None) != unique_name
        ):
            logger.warning(
                "twilio_voice_intelligence_unique_name_mismatch",
                service_sid=known_sid,
                expected=unique_name,
                actual=getattr(service, "unique_name", None),
            )
            service = None

    if service is None:
        for candidate in services_resource.list(limit=200):
            if getattr(candidate, "unique_name", None) == unique_name:
                service = candidate
                break

    if service is None:
        created = services_resource.create(
            unique_name=unique_name,
            friendly_name=friendly_name,
            webhook_url=webhook_url,
            webhook_http_method="POST",
            # Auto-create transcripts off; we kick them off explicitly per call.
            auto_transcribe=False,
            # Don't copy media into Twilio's data lake — we already store the
            # recording on the call's account and don't want a second copy.
            data_logging=False,
        )
        logger.info(
            "twilio_voice_intelligence_created",
            service_sid=created.sid,
            friendly_name=friendly_name,
            unique_name=unique_name,
            webhook_url=webhook_url,
        )
        return created.sid

    webhook_matches = (
        getattr(service, "webhook_url", None) == webhook_url
        and (getattr(service, "webhook_http_method", None) or "POST") == "POST"
    )
    if webhook_matches:
        logger.info(
            "twilio_voice_intelligence_exists",
            service_sid=service.sid,
            friendly_name=friendly_name,
        )
        return service.sid

    updated = services_resource(service.sid).update(
        webhook_url=webhook_url,
        webhook_http_method="POST",
    )
    logger.info(
        "twilio_voice_intelligence_updated",
        service_sid=updated.sid,
        friendly_name=friendly_name,
        previous_webhook_url=getattr(service, "webhook_url", None) or None,
    )
    return updated.sid


def _build_inbox_twilio_client(
    inbox: UcInbox, settings: Settings
) -> TwilioClient | None:
    """Build a Twilio REST client scoped to the inbox's owning account.

    - Primary inbox: uses platform settings credentials.
    - Custom inbox: uses the carrier's own credentials decrypted from
      the inbox's phone channel config. Falls back to ``None`` (skip
      provisioning) if the carrier hasn't entered credentials yet —
      we never silently fall back to platform creds for a custom
      inbox because that would wire the carrier's number into the
      platform's Twilio account.
    """
    if inbox.type == UcInboxType.primary:
        return build_twilio_client(settings)

    creds = get_phone_credentials(inbox)
    account_sid = creds["twilio_account_sid"]
    api_key_sid = creds["twilio_api_key_sid"]
    api_key_secret = creds["twilio_api_key_secret"]
    auth_token = creds["twilio_auth_token"]

    has_account_sid = bool(account_sid) and account_sid not in _PLACEHOLDER_VALUES
    has_api_key = (
        bool(api_key_sid)
        and api_key_sid not in _PLACEHOLDER_VALUES
        and bool(api_key_secret)
        and api_key_secret not in _PLACEHOLDER_VALUES
    )
    has_auth_token = bool(auth_token) and auth_token not in _PLACEHOLDER_VALUES

    if not has_account_sid or not (has_api_key or has_auth_token):
        return None
    if has_api_key:
        return TwilioClient(api_key_sid, api_key_secret, account_sid)
    return TwilioClient(account_sid, auth_token)


async def provision_voice_for_inbox(
    db: AsyncSession,
    inbox: UcInbox,
    settings: Settings,
    base_url: str,
) -> None:
    """Provision Twilio voice + SMS webhooks for ``inbox`` against the
    owning Twilio account, and persist the resolved TwiML App SID.

    For custom inboxes the Twilio client is built from the carrier's
    own decrypted credentials (stored on the phone channel config).
    For the primary inbox it uses the platform settings credentials.

    Wiring done in one pass:
      1. Find-or-create a TwiML App with a deterministic friendly name
         and sync its voice + status callback URLs to ``base_url``.
      2. Assign that TwiML App to ``inbox.phone_number`` (clears any
         stale per-number ``voice_url`` / ``status_callback``).
      3. Point the same number's ``sms_url`` at the platform inbound
         SMS webhook so messages route into the correct inbox via the
         To-number lookup in the webhook handler.

    Skips (with a log) when the inbox is not voice-capable:
      - no phone_number,
      - custom inbox without a ``carrier_id``,
      - custom inbox without operator-supplied Twilio credentials.

    Idempotent: re-running with the same inbox state is a no-op on Twilio.
    """
    if not inbox.phone_number:
        logger.info(
            "inbox_voice_provision_skipped",
            reason="no phone_number",
            inbox_id=inbox.id,
        )
        return

    env = settings.ENV

    if inbox.type == UcInboxType.primary:
        friendly_name = primary_friendly_name(env)
        vi_friendly_name = primary_voice_intelligence_friendly_name(env)
        vi_unique_name = primary_voice_intelligence_unique_name(env)
    elif inbox.carrier_id is not None:
        friendly_name = carrier_friendly_name(inbox.carrier_id, env)
        vi_friendly_name = carrier_voice_intelligence_friendly_name(
            inbox.carrier_id, env
        )
        vi_unique_name = carrier_voice_intelligence_unique_name(inbox.carrier_id, env)
    else:
        logger.warning(
            "inbox_voice_provision_skipped",
            reason="custom inbox has no carrier_id",
            inbox_id=inbox.id,
        )
        return

    client = _build_inbox_twilio_client(inbox, settings)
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

    # Provision a Voice Intelligence service on the same Twilio account that
    # owns the recordings. VI services are account-scoped, so each carrier
    # sub-account needs its own — using the platform service against a
    # sub-account's RecordingSid would 404. The resolved SID rides on the
    # inbox's additional_attributes so transcription.py can look it up.
    known_vi_sid = (inbox.additional_attributes or {}).get(
        "voice_intelligence_service_sid"
    )
    vi_sid = await register_voice_intelligence_service(
        client=client,
        base_url=base_url,
        friendly_name=vi_friendly_name,
        unique_name=vi_unique_name,
        known_service_sid=known_vi_sid,
    )
    if vi_sid and vi_sid != known_vi_sid:
        from sqlalchemy.orm.attributes import flag_modified

        attrs = dict(inbox.additional_attributes or {})
        attrs["voice_intelligence_service_sid"] = vi_sid
        inbox.additional_attributes = attrs
        flag_modified(inbox, "additional_attributes")
        await inbox.save(db)
        logger.info(
            "inbox_voice_intelligence_provisioned",
            inbox_id=inbox.id,
            voice_intelligence_service_sid=vi_sid,
        )

    # Point the same number's sms_url at the platform SMS webhook so
    # inbound messages reach process_sms_event and are routed to this
    # inbox by To-number lookup.
    await register_sms_webhook(
        client=client,
        phone_number=inbox.phone_number,
        base_url=base_url,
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
        # Defense in depth: a stored SID can outlive the env it was created
        # in (e.g. prod DB cloned into dev). If the fetched app's name doesn't
        # match the env-scoped friendly_name we expect, ignore it and let
        # the find-by-name path resolve or create the right one.
        if app is not None and app.friendly_name != friendly_name:
            logger.warning(
                "twilio_twiml_app_friendly_name_mismatch",
                twiml_app_sid=known_sid,
                expected=friendly_name,
                actual=app.friendly_name,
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
