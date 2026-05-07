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
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from fleetmule_core.db.session import get_db
from fleetmule_core.models.uc_inbox import UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant

from src.api.deps import (
    AsyncSessionDep,
    CurrentUser,
    authenticate_request_with_optional_token,
    get_uc_db,
    get_uc_dispatcher,
    get_uc_redis,
)
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.operator_identity import (
    inbox_id_from_identity,
    user_id_from_identity,
)
from src.services.unifiedchat_service.calls.recording_auth import (
    resolve_recording_auth,
)
from src.services.unifiedchat_service.inbox_channels import get_phone_credentials
from src.services.unifiedchat_service.inbox_resolver import (
    list_voice_inboxes_for_user,
    resolve_transport_inbox,
)
from src.settings import settings
from src.workers.celery_app import app as celery_app

logger = structlog.get_logger(__name__)
router = APIRouter()


# Redis sorted set: member = operator identity, score = unix expiry timestamp.
# Readers filter out expired entries via ZRANGEBYSCORE with a floor of now;
# writers refresh the score on every heartbeat so live browsers stay above it.
VOICE_PRESENCE_KEY = "uc:voice:online"

# Companion sorted set tracking which identities are *engaged* in a call —
# either ringing on a device or actively in-progress. The fan-out logic
# in /voice excludes any identity whose user_id is in this set, and the
# outbound-initiate path rejects new calls for engaged users.
#
# Same TTL semantics as the presence set: the browser refreshes its
# busy entry on every /heartbeat while it's ringing or in a call, and
# stops refreshing once the Device returns to idle. Stale entries
# (browser closed mid-call, network drop) auto-expire so the user
# isn't stuck "busy" forever.
VOICE_BUSY_KEY = "uc:voice:busy"

# How long a single registration stays "live" without a heartbeat. Picked to
# comfortably exceed the heartbeat interval (60 s on the frontend) so a
# dropped heartbeat doesn't immediately evict an otherwise-healthy Device.
VOICE_PRESENCE_TTL_SECONDS = 120


class VoiceTokensRequest(BaseModel):
    """Body for ``POST /voice/tokens``.

    The frontend passes the identities currently in flight on the browser
    (one per Device) so the mint reuses them when possible — that keeps
    the heartbeat target and the server-side presence entry consistent
    across the hourly tokenWillExpire refresh. Identities that don't
    correspond to any inbox the user can still access are simply ignored.
    """

    identities: list[str] = []


class VoiceTokenEntry(BaseModel):
    token: str
    identity: str
    ttl: int
    inbox_id: int
    inbox_type: str
    carrier_id: int | None = None


class SkippedInbox(BaseModel):
    """Why a particular inbox didn't make it into ``tokens``.

    Surfaced in the response so the frontend (and curl-driven debugging)
    can tell the difference between "user has no accessible inboxes" and
    "every inbox the user can see is half-provisioned" — empty token
    list looks identical from outside otherwise.
    """

    inbox_id: int
    inbox_type: str
    carrier_id: int | None = None
    reason: str  # "no_twiml_app_sid" | "no_creds"


class VoiceTokensResponse(BaseModel):
    """One entry per inbox the user can transact voice on.

    Each token is signed with that inbox's owning Twilio account
    (primary → platform; custom → carrier sub-account). The frontend
    registers one Voice SDK Device per entry so inbound calls hitting
    *any* of those accounts can resolve the user's ``<Client>`` identity.

    ``skipped`` enumerates inboxes that were considered but excluded —
    typically because voice provisioning hasn't completed (no TwiML App
    SID) or the carrier hasn't entered their Twilio credentials yet.
    """

    tokens: list[VoiceTokenEntry]
    skipped: list[SkippedInbox] = []


class VoicePresenceRequest(BaseModel):
    identity: str
    # When the browser's Twilio Device is ringing (incoming invite) or in
    # a call, the heartbeat reports ``is_busy=True`` so the platform can
    # exclude this identity from new incoming-call fan-out and reject
    # outbound calls the same user tries to start. Defaults to False so
    # /offline / clean-unmount paths don't accidentally mark a user busy.
    is_busy: bool = False


def _identity_for(user_id: int, inbox_id: int) -> str:
    """Generate a per-session, per-inbox operator identity.

    Format: ``operator-{user_id}-{inbox_id}-{hex}``.

    The ``inbox_id`` segment is what lets the inbound /voice fan-out
    pick the right ``<Client>`` — only Devices registered against the
    Twilio account that owns the called number can be reached, so we
    embed the inbox so we can filter by it. The random hex suffix keeps
    each browser tab/session a separate ``<Client>`` leg, so reject/hangup
    in one tab doesn't race-cancel calls in another.
    """
    return f"operator-{user_id}-{inbox_id}-{secrets.token_hex(4)}"


def _identity_belongs_to(identity: str, user_id: int) -> bool:
    """Guardrail: enforce that a heartbeat/offline call references the
    caller's own identity, not someone else's — otherwise any authenticated
    user could sign other operators off mid-call.

    Accepts both the new ``operator-{user_id}-{inbox_id}-{hex}`` format
    and the legacy ``operator-{user_id}-{hex}`` format so a token issued
    before this change keeps working until it expires.
    """
    return identity.startswith(f"operator-{user_id}-")


async def _register_presence(redis: Any, identity: str) -> None:
    now = int(time.time())
    await redis.zadd(VOICE_PRESENCE_KEY, {identity: now + VOICE_PRESENCE_TTL_SECONDS})


async def _deregister_presence(redis: Any, identity: str) -> None:
    await redis.zrem(VOICE_PRESENCE_KEY, identity)
    # Going offline always implies "no longer busy" — clear any busy entry
    # so a dropped browser doesn't leave the user marked engaged.
    await redis.zrem(VOICE_BUSY_KEY, identity)


async def _register_busy(redis: Any, identity: str) -> None:
    """Mark ``identity`` as engaged in a call (ringing or in-progress)."""
    now = int(time.time())
    await redis.zadd(VOICE_BUSY_KEY, {identity: now + VOICE_PRESENCE_TTL_SECONDS})


async def _deregister_busy(redis: Any, identity: str) -> None:
    await redis.zrem(VOICE_BUSY_KEY, identity)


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


async def get_busy_user_ids(redis: Any) -> set[int]:
    """Return user ids whose any browser identity is currently engaged.

    Uses the same TTL-floor pattern as ``get_online_operators`` so stale
    entries (browser closed mid-call, dropped heartbeat, network blip)
    are pruned in place rather than locking the user out indefinitely.

    The decline rule operates at the *user* level — multi-tab users
    where one tab is on a call should still suppress invites to their
    other tabs. Callers should consult this set before fanning out
    inbound invites and before placing outbound calls.
    """
    now = int(time.time())
    await redis.zremrangebyscore(VOICE_BUSY_KEY, "-inf", now - 1)
    members = await redis.zrangebyscore(VOICE_BUSY_KEY, now, "+inf")
    decoded = [m.decode() if isinstance(m, bytes) else m for m in members]
    user_ids = {user_id_from_identity(m) for m in decoded}
    user_ids.discard(None)
    return user_ids  # type: ignore[return-value]


async def is_user_busy(redis: Any, user_id: int) -> bool:
    """Return True when *any* identity belonging to ``user_id`` is engaged."""
    return user_id in await get_busy_user_ids(redis)


def _voice_sdk_creds_for_inbox(
    inbox: Any,
) -> tuple[str, str, str] | None:
    """Return ``(account_sid, api_key_sid, api_key_secret)`` for the inbox's
    Twilio account, or ``None`` if the operator hasn't configured them yet.

    Voice SDK access tokens must be signed with an API Key — the auth-token
    fallback used elsewhere isn't accepted by ``AccessToken``. Custom
    inboxes read the carrier's encrypted phone-channel creds; the primary
    inbox reads platform settings.
    """
    if inbox.type == UcInboxType.primary:
        account_sid = settings.unifiedchat.twilio.account_sid
        api_key_sid = settings.unifiedchat.twilio.api_key_sid
        api_key_secret = settings.unifiedchat.twilio.api_key_secret.get_secret_value()
    else:
        creds = get_phone_credentials(inbox)
        account_sid = creds["twilio_account_sid"]
        api_key_sid = creds["twilio_api_key_sid"]
        api_key_secret = creds["twilio_api_key_secret"]

    if not (account_sid and api_key_sid and api_key_secret):
        return None
    return account_sid, api_key_sid, api_key_secret


@router.post("/tokens", response_model=VoiceTokensResponse)
async def mint_voice_tokens(
    current_user: CurrentUser,
    db: AsyncSessionDep,
    body: VoiceTokensRequest | None = None,
    redis: Any = Depends(get_uc_redis),
) -> Any:
    """Mint Voice SDK access tokens for every inbox the user can act on.

    The browser registers one Twilio Device per token because each
    inbox's calls flow through its owning Twilio account (primary →
    platform settings; custom → carrier sub-account), and a Device is
    bound to a single account by its access token.

    Access rules (from ``list_voice_inboxes_for_user``):
      - super_admin / admin: primary + every custom inbox.
      - manager / regular users: every custom inbox for carriers they're
        a member of (no primary).

    Inboxes that haven't been provisioned (no ``twiml_app_sid``) or whose
    Twilio creds aren't filled in yet are silently skipped — the
    response simply omits them rather than 503-ing the whole mint, so a
    user with three inboxes whose 3rd one is half-configured still gets
    Devices for the other two.

    Identity reuse across hourly token refreshes: pass the live
    identities in ``body.identities``. For each accessible inbox the
    mint reuses the matching identity (same ``user_id`` and
    ``inbox_id``) instead of generating a fresh one — that keeps the
    server-side presence/busy entries consistent across rotation.
    """
    inboxes = await list_voice_inboxes_for_user(db, current_user)
    requested = list((body.identities if body else []) or [])

    entries: list[VoiceTokenEntry] = []
    skipped: list[SkippedInbox] = []

    for inbox in inboxes:
        # When the carrier inbox flags ``use_system_default`` for the phone
        # channel, voice transport falls back to the platform primary
        # inbox: the access token is signed with primary's Twilio account
        # and grants the primary's TwiML App. The entry's ``inbox_id`` and
        # ``identity`` still reference the carrier inbox, so the browser
        # registers a Device keyed by that id and ``placeCall`` finds it.
        try:
            transport = await resolve_transport_inbox(db, inbox, "phone")
        except HTTPException:
            # Fallback was requested but the primary inbox isn't
            # provisioned — surface the same way as the original missing-
            # twiml-app skip so the frontend can render the inbox in a
            # half-provisioned state instead of failing the whole mint.
            skipped.append(
                SkippedInbox(
                    inbox_id=inbox.id,
                    inbox_type=str(inbox.type),
                    carrier_id=inbox.carrier_id,
                    reason="no_twiml_app_sid",
                )
            )
            continue

        if not transport.twiml_app_sid:
            skipped.append(
                SkippedInbox(
                    inbox_id=inbox.id,
                    inbox_type=str(inbox.type),
                    carrier_id=inbox.carrier_id,
                    reason="no_twiml_app_sid",
                )
            )
            continue

        creds = _voice_sdk_creds_for_inbox(transport)
        if creds is None:
            skipped.append(
                SkippedInbox(
                    inbox_id=inbox.id,
                    inbox_type=str(inbox.type),
                    carrier_id=inbox.carrier_id,
                    reason="no_creds",
                )
            )
            continue
        account_sid, api_key_sid, api_key_secret = creds

        identity: str | None = None
        for req_id in requested:
            if (
                _identity_belongs_to(req_id, current_user.id)
                and inbox_id_from_identity(req_id) == inbox.id
            ):
                identity = req_id
                break
        if identity is None:
            identity = _identity_for(current_user.id, inbox.id)

        ttl = 3600
        token = AccessToken(
            account_sid,
            api_key_sid,
            api_key_secret,
            identity=identity,
            ttl=ttl,
        )
        token.add_grant(
            VoiceGrant(
                incoming_allow=True,
                outgoing_application_sid=transport.twiml_app_sid,
            )
        )

        await _register_presence(redis, identity)

        entries.append(
            VoiceTokenEntry(
                token=token.to_jwt(),
                identity=identity,
                ttl=ttl,
                inbox_id=inbox.id,
                inbox_type=str(inbox.type),
                carrier_id=inbox.carrier_id,
            )
        )

    logger.info(
        "twilio_voice_tokens_minted",
        user_id=current_user.id,
        user_role=str(current_user.role),
        accessible_inbox_count=len(inboxes),
        token_count=len(entries),
        skipped=[s.model_dump() for s in skipped],
    )
    return VoiceTokensResponse(tokens=entries, skipped=skipped)


@router.post("/heartbeat")
async def voice_heartbeat(
    body: VoicePresenceRequest,
    current_user: CurrentUser,
    redis: Any = Depends(get_uc_redis),
) -> dict:
    """Refresh the TTL on this operator's presence (and busy) entries.

    The frontend calls this on an interval shorter than
    ``VOICE_PRESENCE_TTL_SECONDS``. Missing a few heartbeats is recoverable
    (the next one re-registers), but going silent for the full TTL window
    evicts the Device from the fan-out list until the next heartbeat.

    ``is_busy`` is the browser's report of whether its Twilio Device is
    ringing or actively in a call. While true the heartbeat refreshes the
    busy entry; when it flips back to false the busy entry is removed
    immediately (rather than waiting for TTL) so a finished call clears
    the lock without delay. If the browser goes silent altogether the
    busy entry expires via the same TTL as presence.
    """
    if not _identity_belongs_to(body.identity, current_user.id):
        raise HTTPException(status_code=403, detail="Identity mismatch")
    await _register_presence(redis, body.identity)
    if body.is_busy:
        await _register_busy(redis, body.identity)
    else:
        await _deregister_busy(redis, body.identity)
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

    auth_sid, auth_secret = await resolve_recording_auth(db, message)
    url = recording_url if recording_url.endswith(".wav") else f"{recording_url}.wav"

    async with httpx.AsyncClient(timeout=60.0) as http:
        try:
            resp = await http.get(
                url, auth=(auth_sid, auth_secret), follow_redirects=True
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
    regenerate: bool = Query(default=False),
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Enqueue transcription for a saved call recording.

    Operators kick this off explicitly from the call bubble; transcription is
    no longer auto-fired when Twilio finishes the recording. Idempotent for
    in-flight or completed transcripts — the task itself is a no-op when no
    recording URL is attached.

    Pass ``regenerate=true`` to force a fresh run when a cached transcript
    or summary already exists. Used by the modal's retry button when only
    the summary half of the pipeline failed (transcript is ``ready`` so
    the cache short-circuit would otherwise block re-running).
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
    # ``regenerate=true`` bypasses the cache so a failed-summary retry can
    # actually re-run the pipeline (transcript is ``ready`` in that case so
    # the cached path would otherwise block).
    transcript = data.get("transcript") or {}
    transcript_status = transcript.get("status")
    if not regenerate:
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
        regenerate=regenerate,
    )
    return {"ok": True, "call_sid": call_sid, "transcript_status": "queued"}


class _MarkActionExecutedBody(BaseModel):
    resource_ref: dict[str, Any] | None = None


@router.post(
    "/calls/{call_sid}/summary/actions/{action_id}/executed",
    status_code=status.HTTP_200_OK,
)
async def mark_call_summary_action_executed(
    call_sid: str,
    action_id: str,
    body: _MarkActionExecutedBody,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
    dispatcher=Depends(get_uc_dispatcher),
):
    """Stamp a suggested action as executed on the persisted call summary.

    The frontend's modal POSTs the actual action (create task, update
    candidate, etc.) to its existing domain endpoint using its own API
    client — that path keeps native RBAC and validation. Once the modal
    succeeds it calls this endpoint with an optional ``resource_ref``
    pointing at what was just created/updated, and we record the
    executed-state on the matching action so the UI badges it as done
    and other operators see the change live via MESSAGE_UPDATED.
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

    attrs = dict(message.content_attributes or {})
    data = dict(attrs.get("data") or {})
    summary = dict(data.get("summary") or {})
    actions = list(summary.get("suggested_actions") or [])

    target_index = next(
        (i for i, a in enumerate(actions) if a.get("id") == action_id),
        None,
    )
    if target_index is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    updated = dict(actions[target_index])
    if updated.get("executed_at"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Action already marked executed.",
        )
    updated["executed_at"] = datetime.now(UTC).isoformat()
    updated["executed_by_user_id"] = current_user.id
    updated["executed_resource_ref"] = body.resource_ref
    actions[target_index] = updated

    summary["suggested_actions"] = actions
    data["summary"] = summary
    attrs["data"] = data
    message.content_attributes = attrs
    flag_modified(message, "content_attributes")
    await message.save(db)

    await dispatcher.dispatch(
        UcEventType.MESSAGE_UPDATED,
        {
            "carrier_id": message.carrier_id,
            "conversation_id": message.conversation_id,
            "message_id": message.id,
            "status": message.status,
            "content_attributes": attrs,
            "event": UcEventType.MESSAGE_UPDATED.value,
        },
    )

    logger.info(
        "call_summary_action_executed",
        call_sid=call_sid,
        action_id=action_id,
        action_code=updated.get("code"),
        user_id=current_user.id,
        resource_ref=body.resource_ref,
    )
    return {"ok": True, "action": updated}
