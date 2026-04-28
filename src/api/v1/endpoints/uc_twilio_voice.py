"""Twilio Voice SDK — browser client access tokens + operator presence.

Outbound TwiML for browser-SDK calls is served by the unified voice webhook
at ``/api/v1/unifiedchat/webhooks/calls/voice`` (configured on the platform
TwiML App at startup). This module:

1. Mints short-lived Voice SDK access tokens whose ``identity`` is unique
   per browser session (``operator-{user_id}-{session_hex}``). Unique
   identities let ``<Dial>`` fan out to one ``<Client>`` child per live
   Device, so each operator's Device is an independent leg — rejecting on
   one Device doesn't tear down the ``<Dial>`` for the others.
2. Tracks which identities are currently online via a Redis sorted set
   (``VOICE_PRESENCE_KEY``) keyed by ``member=identity, score=expiry_ts``.
   Presence is established on token mint, refreshed by browser heartbeats,
   and removed on explicit sign-off (or reaped by TTL on stale entries).

The TwiML App SID embedded in each token is resolved from the caller's
inbox (primary for system users, carrier-specific for tenant users) — not
from a global setting — so voice-enabled tenants can each have their own
TwiML App.
"""

import secrets
import time
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from fleetmule_core.db.session import get_db
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant

from src.api.deps import (
    AsyncSessionDep,
    CurrentUser,
    authenticate_request_with_optional_token,
    get_uc_db,
    get_uc_redis,
)
from src.services.unifiedchat_service.inbox_resolver import resolve_inbox_for_user
from src.settings import settings
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


# Redis sorted set: member = operator identity, score = unix expiry timestamp.
# Readers filter out expired entries via ZRANGEBYSCORE with a floor of now;
# writers refresh the score on every heartbeat so live browsers stay above it.
VOICE_PRESENCE_KEY = "uc:voice:online"

# How long a single registration stays "live" without a heartbeat. Picked to
# comfortably exceed the heartbeat interval (60 s on the frontend) so a
# dropped heartbeat doesn't immediately evict an otherwise-healthy Device.
VOICE_PRESENCE_TTL_SECONDS = 120


class VoiceTokenRequest(BaseModel):
    carrier_id: int | None = None
    # When set to an identity that belongs to the caller, the new token reuses
    # it instead of generating a fresh one. Used by the frontend's hourly
    # tokenWillExpire refresh so a long-lived Device keeps the same identity
    # (and presence entry) across token rotations.
    identity: str | None = None


class VoiceTokenResponse(BaseModel):
    token: str
    identity: str
    ttl: int


class VoicePresenceRequest(BaseModel):
    identity: str


def _identity_for(user_id: int) -> str:
    """Generate a per-session operator identity.

    Using a random suffix per mint — instead of ``operator-{user_id}`` alone —
    makes each browser tab/session its own ``<Client>`` leg in the ``<Dial>``
    fan-out, so reject/hangup in one tab doesn't race-cancel the call in
    another tab belonging to the same user.
    """
    return f"operator-{user_id}-{secrets.token_hex(4)}"


def _identity_belongs_to(identity: str, user_id: int) -> bool:
    """Guardrail: enforce that a heartbeat/offline call references the
    caller's own identity, not someone else's — otherwise any authenticated
    user could sign other operators off mid-call."""
    return identity.startswith(f"operator-{user_id}-")


async def _register_presence(redis: Any, identity: str) -> None:
    now = int(time.time())
    await redis.zadd(VOICE_PRESENCE_KEY, {identity: now + VOICE_PRESENCE_TTL_SECONDS})


async def _deregister_presence(redis: Any, identity: str) -> None:
    await redis.zrem(VOICE_PRESENCE_KEY, identity)


async def get_online_operators(redis: Any) -> list[str]:
    """Return the live operator identities, pruning expired entries in-place.

    Stale entries (browsers that crashed or lost connectivity without signing
    off) expire naturally once their heartbeat lapses. We prune them here so
    the sorted set doesn't grow without bound.
    """
    now = int(time.time())
    # Drop entries whose expiry is already in the past.
    await redis.zremrangebyscore(VOICE_PRESENCE_KEY, "-inf", now - 1)
    members = await redis.zrangebyscore(VOICE_PRESENCE_KEY, now, "+inf")
    return [m.decode() if isinstance(m, bytes) else m for m in members]


@router.post("/token", response_model=VoiceTokenResponse)
async def mint_voice_token(
    current_user: CurrentUser,
    db: AsyncSessionDep,
    body: VoiceTokenRequest | None = None,
    redis: Any = Depends(get_uc_redis),
) -> Any:
    """Mint a short-lived Twilio Voice SDK access token for an operator browser.

    Routing:
      - System users (super_admin / admin / manager): always use the
        platform primary inbox; ``carrier_id`` is ignored.
      - Carrier users: must pass ``carrier_id`` — the token uses that
        carrier's TwiML App SID.

    Each mint produces a *new* identity (``operator-{user_id}-{hex}``), so
    the same user opening two tabs gets two independent Devices. The new
    identity is registered in the Redis presence set at issue time and
    must be refreshed via ``/heartbeat`` before it expires.
    """
    account_sid = settings.unifiedchat.twilio.account_sid
    api_key_sid = settings.unifiedchat.twilio.api_key_sid
    api_key_secret = settings.unifiedchat.twilio.api_key_secret.get_secret_value()

    if not (account_sid and api_key_sid and api_key_secret):
        raise HTTPException(
            status_code=503,
            detail=(
                "Twilio Voice SDK is not configured — set "
                "APP_UNIFIEDCHAT__TWILIO__ACCOUNT_SID, "
                "APP_UNIFIEDCHAT__TWILIO__API_KEY_SID, "
                "APP_UNIFIEDCHAT__TWILIO__API_KEY_SECRET"
            ),
        )

    carrier_id = body.carrier_id if body else None
    inbox = await resolve_inbox_for_user(db, current_user, carrier_id=carrier_id)
    if not inbox.twiml_app_sid:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Inbox {inbox.id} has no TwiML App SID — "
                "voice is not provisioned for this inbox yet"
            ),
        )

    requested_identity = body.identity if body else None
    identity = (
        requested_identity
        if requested_identity
        and _identity_belongs_to(requested_identity, current_user.id)
        else _identity_for(current_user.id)
    )
    ttl = 3600  # 1 hour

    token = AccessToken(
        account_sid,
        api_key_sid,
        api_key_secret,
        identity=identity,
        ttl=ttl,
    )
    voice_grant = VoiceGrant(
        incoming_allow=True,
        outgoing_application_sid=inbox.twiml_app_sid,
    )
    token.add_grant(voice_grant)

    await _register_presence(redis, identity)

    logger.info(
        "twilio_voice_token_minted",
        user_id=current_user.id,
        identity=identity,
        inbox_id=inbox.id,
        inbox_type=str(inbox.type),
    )

    return VoiceTokenResponse(token=token.to_jwt(), identity=identity, ttl=ttl)


@router.post("/heartbeat")
async def voice_heartbeat(
    body: VoicePresenceRequest,
    current_user: CurrentUser,
    redis: Any = Depends(get_uc_redis),
) -> dict:
    """Refresh the TTL on this operator's presence entry.

    The frontend calls this on an interval shorter than
    ``VOICE_PRESENCE_TTL_SECONDS``. Missing a few heartbeats is recoverable
    (the next one re-registers), but going silent for the full TTL window
    evicts the Device from the fan-out list until the next heartbeat.
    """
    if not _identity_belongs_to(body.identity, current_user.id):
        raise HTTPException(status_code=403, detail="Identity mismatch")
    await _register_presence(redis, body.identity)
    return {"ok": True}


@router.post("/offline")
async def voice_offline(
    body: VoicePresenceRequest,
    current_user: CurrentUser,
    redis: Any = Depends(get_uc_redis),
) -> dict:
    """Explicitly remove this Device from the fan-out list.

    Called on clean unmount / Device teardown so a signed-off browser stops
    receiving call invites immediately instead of staying in the set until
    its TTL expires.
    """
    if not _identity_belongs_to(body.identity, current_user.id):
        raise HTTPException(status_code=403, detail="Identity mismatch")
    await _deregister_presence(redis, body.identity)
    return {"ok": True}


@router.get("/recording/{call_sid}")
async def get_call_recording(
    call_sid: str,
    request: Request,
    token: str | None = Query(default=None, max_length=500),
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Stream a Twilio dual-channel call recording to the browser.

    Twilio's media URLs require HTTP Basic auth, which ``<audio src>`` can't
    send, so this endpoint authenticates the caller (header *or* ``?token``
    query param), verifies they can access the call's carrier, and proxies
    the WAV bytes from Twilio using server-side API-key credentials.
    """
    user = await authenticate_request_with_optional_token(request, token)

    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    # Tenant isolation — match the membership-check pattern from
    # uc_attachments.proxy_email_attachment.
    if user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
        if message.carrier_id is not None:
            membership = await main_db.exec(
                select(UserCarrierRole.carrier_id).where(
                    UserCarrierRole.user_id == user.id,
                    UserCarrierRole.carrier_id == message.carrier_id,
                )
            )
            if membership.first() is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}
    recording_url = data.get("call_recording_url")
    if not recording_url:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    twilio = settings.unifiedchat.twilio
    secret = twilio.api_key_secret
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    url = recording_url if recording_url.endswith(".wav") else f"{recording_url}.wav"

    async with httpx.AsyncClient(timeout=60.0) as http:
        try:
            resp = await http.get(
                url, auth=(twilio.api_key_sid, secret), follow_redirects=True
            )
        except httpx.RequestError as exc:
            logger.warning(
                "twilio_recording_proxy_failed", call_sid=call_sid, error=str(exc)
            )
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY) from None
        if resp.status_code != 200:
            logger.warning(
                "twilio_recording_proxy_bad_status",
                call_sid=call_sid,
                status_code=resp.status_code,
            )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    return Response(
        content=resp.content,
        media_type="audio/wav",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.post("/calls/{call_sid}/transcribe", status_code=status.HTTP_202_ACCEPTED)
async def trigger_call_transcription(
    call_sid: str,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Enqueue transcription for a saved call recording.

    Operators kick this off explicitly from the call bubble; transcription is
    no longer auto-fired when Twilio finishes the recording. Idempotent for
    in-flight or completed transcripts — the task itself is a no-op when no
    recording URL is attached.
    """
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
        if message.carrier_id is not None:
            membership = await main_db.exec(
                select(UserCarrierRole.carrier_id).where(
                    UserCarrierRole.user_id == current_user.id,
                    UserCarrierRole.carrier_id == message.carrier_id,
                )
            )
            if membership.first() is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}
    if not data.get("call_recording_url"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No recording is attached to this call yet.",
        )

    # Short-circuit if we already have a usable transcript or one is in flight.
    # The frontend's isReady check should keep us out of here in the happy path,
    # but defending here prevents duplicate Gemini work on accidental re-POSTs
    # or a race between click and the MESSAGE_UPDATED WebSocket event.
    transcript = data.get("transcript") or {}
    transcript_status = transcript.get("status")
    if transcript_status == "ready" and transcript.get("dialogue") is not None:
        logger.info(
            "call_transcription_skipped_cached",
            call_sid=call_sid,
            user_id=current_user.id,
        )
        return {"ok": True, "call_sid": call_sid, "transcript_status": "ready"}
    if transcript_status == "processing":
        logger.info(
            "call_transcription_skipped_in_flight",
            call_sid=call_sid,
            user_id=current_user.id,
        )
        return {
            "ok": True,
            "call_sid": call_sid,
            "transcript_status": "processing",
        }

    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_transcription",
        args=[{"CallSid": call_sid}],
    )
    logger.info(
        "call_transcription_triggered",
        call_sid=call_sid,
        user_id=current_user.id,
    )
    return {"ok": True, "call_sid": call_sid, "transcript_status": "queued"}
