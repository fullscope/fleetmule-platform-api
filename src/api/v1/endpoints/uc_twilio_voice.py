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

import asyncio
import secrets
import time
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from fleetmule_core.db.session import get_db
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.twiml.voice_response import VoiceResponse

from src.api.deps import (
    AsyncSessionDep,
    CurrentUser,
    CurrentUserId,
    authenticate_request,
    get_uc_db,
    get_uc_dispatcher,
    get_uc_redis,
)
from src.events.types import UcEventType
from src.services.unifiedchat_service.calls.fanout import (
    count_switch_candidates,
    drop_non_member_identities,
    resolve_call_audience,
    select_fanout_identities,
)
from src.services.unifiedchat_service.calls.operator_identity import (
    inbox_id_from_identity,
    user_id_from_identity,
)
from src.services.unifiedchat_service.calls.recording_auth import (
    is_twilio_media_url,
    resolve_recording_auth,
)
from src.services.unifiedchat_service.calls.voice_identities import (
    identities_allowed_by_db,
    remember_identities,
    unrecorded_identities,
)
from src.services.unifiedchat_service.channel_permissions import message_viewable_by
from src.services.unifiedchat_service.conversation_member_service import add_member
from src.services.unifiedchat_service.inbox_channels import get_phone_credentials
from src.services.unifiedchat_service.inbox_resolver import (
    list_voice_inboxes_for_user,
    resolve_transport_inbox,
)
from src.services.unifiedchat_service.providers.twilio_provider import (
    build_twilio_client_for_inbox,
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

# Per-user ceiling on ``POST /voice/tokens`` per clock minute. A healthy
# browser mints once per tab when it loads and once an hour after, so this
# is far above normal use. It exists because a web build that re-minted on
# every leftover ``tokenWillExpire`` timer reached hundreds of mints a minute
# from one user's browser, and those requests held the API's connection
# pool and pushed the database past its connection limit for every service
# sharing it (ENG-890). Open tabs keep running the bundle they loaded, so
# the server bounds it rather than waiting for them to reload.
VOICE_TOKEN_MINTS_PER_MINUTE = 20
VOICE_TOKEN_MINT_KEY = "uc:voice:mints:{user_id}:{minute}"


async def _limit_voice_token_mints(
    user_id: CurrentUserId,
    redis: Any = Depends(get_uc_redis),
) -> None:
    """Refuse a mint past the per-user minute budget, before any DB work.

    Resolved from the JWT and Redis alone, and declared ahead of
    ``CurrentUser`` on the route, so a refused call never takes a pooled
    connection. That ordering is why this is a dependency rather than
    slowapi's decorator, which checks only once every dependency — the
    user lookup included — has run; this app's limiter also counts in
    process memory, not across API tasks.

    A refused refresh leaves the browser's current token in place; a
    refused first mint leaves that tab without calling until it reloads,
    which at this budget only a runaway client reaches. Clock-minute
    windows admit up to twice the budget across a boundary: a guardrail,
    not an exact rate. Redis absent or failing lets the mint through,
    because this is a load guard, not an access check.
    """
    if redis is None:
        return
    key = VOICE_TOKEN_MINT_KEY.format(user_id=user_id, minute=int(time.time()) // 60)
    try:
        count = await redis.incr(key)
        if count == 1:
            # Outlive the minute the key counts, then go.
            await redis.expire(key, 120)
    except Exception:
        logger.warning("twilio_voice_mint_limit_unavailable", exc_info=True)
        return
    if count > VOICE_TOKEN_MINTS_PER_MINUTE:
        if count == VOICE_TOKEN_MINTS_PER_MINUTE + 1:
            logger.warning(
                "twilio_voice_mint_rate_limited",
                limit=VOICE_TOKEN_MINTS_PER_MINUTE,
            )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many voice token requests; retry in a minute.",
            headers={"Retry-After": "60"},
        )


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
    """Body for ``/heartbeat`` and ``/offline``.

    The browser sends one request per tick carrying every identity it holds
    (one per registered Device / inbox) in ``identities``. ``identity``
    (singular) is the legacy single-Device field, still accepted so a cached
    SPA build keeps working; when both are present the union is used.
    """

    identity: str | None = None
    identities: list[str] = Field(default_factory=list, max_length=200)
    # When the browser's Twilio Device is ringing (incoming invite) or in
    # a call, the heartbeat reports ``is_busy=True`` so the platform can
    # exclude this identity from new incoming-call fan-out and reject
    # outbound calls the same user tries to start. Defaults to False so
    # /offline / clean-unmount paths don't accidentally mark a user busy.
    # User-level state, so it applies to every identity in the batch.
    is_busy: bool = False

    def all_identities(self) -> list[str]:
        """Union of the legacy single field and the batch, order-preserving."""
        seen: dict[str, None] = {}
        if self.identity:
            seen[self.identity] = None
        for ident in self.identities:
            if ident:
                seen[ident] = None
        return list(seen)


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


async def _register_presence(redis: Any, *identities: str) -> None:
    """Refresh the presence TTL for one or more identities in one ZADD."""
    if not identities:
        return
    expiry = int(time.time()) + VOICE_PRESENCE_TTL_SECONDS
    await redis.zadd(VOICE_PRESENCE_KEY, dict.fromkeys(identities, expiry))


async def _deregister_presence(redis: Any, *identities: str) -> None:
    if not identities:
        return
    await redis.zrem(VOICE_PRESENCE_KEY, *identities)
    # Going offline always implies "no longer busy" — clear any busy entry
    # so a dropped browser doesn't leave the user marked engaged.
    await redis.zrem(VOICE_BUSY_KEY, *identities)


async def _register_busy(redis: Any, *identities: str) -> None:
    """Mark identities as engaged in a call (ringing or in-progress)."""
    if not identities:
        return
    expiry = int(time.time()) + VOICE_PRESENCE_TTL_SECONDS
    await redis.zadd(VOICE_BUSY_KEY, dict.fromkeys(identities, expiry))


async def _deregister_busy(redis: Any, *identities: str) -> None:
    if not identities:
        return
    await redis.zrem(VOICE_BUSY_KEY, *identities)


async def get_online_operators(redis: Any) -> list[str]:
    """Return the live operator identities, pruning expired entries in-place.

    Returned **newest-first** (highest expiry score, i.e. the most-recently
    refreshed heartbeat). This ordering matters because
    ``select_fanout_identities`` dedupes per user via a stable sort —
    whichever identity appears *first* for a given user is what Twilio
    ends up dialing. A hard-refresh leaves the old identity in the
    presence set for the full TTL window (no /offline call gets sent
    on a page navigation), and dialing that stale identity routes the
    call to a Device that no longer exists → 25 s timeout → voicemail.
    Returning newest-first lets the dedupe pick the live identity.

    Stale entries (browsers that crashed or lost connectivity without
    signing off) expire naturally once their heartbeat lapses. We prune
    them here so the sorted set doesn't grow without bound.
    """
    now = int(time.time())
    # Drop entries whose expiry is already in the past.
    await redis.zremrangebyscore(VOICE_PRESENCE_KEY, "-inf", now - 1)
    members = await redis.zrevrangebyscore(VOICE_PRESENCE_KEY, "+inf", now)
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
    # First, so the budget is spent before ``CurrentUser`` reads the DB.
    _rate_limit: Annotated[None, Depends(_limit_voice_token_mints)],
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

    Access rules (from ``list_voice_inboxes_for_user``, no admin bypass
    for carrier-scoped inboxes per RBAC v2):
      - Every user: every custom inbox for carriers they hold a role in,
        where that role holds the phone channel.
      - super_admin / admin: additionally the platform primary inbox
        (the residual privilege over ``carrier_id IS NULL`` rows).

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

    # What the heartbeat will accept from this user from now on.
    await remember_identities(redis, current_user.id, *(e.identity for e in entries))

    logger.info(
        "twilio_voice_tokens_minted",
        user_id=current_user.id,
        user_role=str(current_user.role),
        accessible_inbox_count=len(inboxes),
        token_count=len(entries),
        skipped=[s.model_dump() for s in skipped],
    )
    return VoiceTokensResponse(tokens=entries, skipped=skipped)


async def _assert_owns_identities(
    identities: list[str], user_id: int, redis: Any, db: AsyncSession
) -> None:
    """403 unless every identity is one this user was issued.

    All-or-nothing, before any write. The prefix check alone admitted any
    inbox id inside ``operator-{user}-{inbox}-{hex}``; the identity must
    also be recorded for the user at mint. One that is not (a tab minted
    before identities were recorded) is checked once against the inboxes the
    user may take calls on and recorded if it passes — ``db`` is only used
    then, so the steady-state heartbeat stays Redis-only.
    """
    for identity in identities:
        if not _identity_belongs_to(identity, user_id):
            raise HTTPException(status_code=403, detail="Identity mismatch")
    if redis is None:
        logger.warning("twilio_voice_identity_check_without_redis", user_id=user_id)
        return
    unrecorded = await unrecorded_identities(redis, user_id, identities)
    if not unrecorded:
        return
    if not await identities_allowed_by_db(db, user_id, unrecorded):
        logger.warning(
            "twilio_voice_identity_refused",
            user_id=user_id,
            inbox_ids=sorted({inbox_id_from_identity(i) for i in unrecorded}),
        )
        raise HTTPException(status_code=403, detail="Identity mismatch")
    await remember_identities(redis, user_id, *unrecorded)


@router.post("/heartbeat")
async def voice_heartbeat(
    body: VoicePresenceRequest,
    user_id: CurrentUserId,
    db: AsyncSessionDep,
    redis: Any = Depends(get_uc_redis),
) -> dict:
    """Refresh the TTL on this operator's presence (and busy) entries.

    The frontend calls this on an interval shorter than
    ``VOICE_PRESENCE_TTL_SECONDS``, sending every identity it holds in one
    request. Missing a few heartbeats is recoverable (the next one
    re-registers), but going silent for the full TTL window evicts the
    Device from the fan-out list until the next heartbeat.

    ``is_busy`` is the browser's report of whether its Twilio Device is
    ringing or actively in a call. While true the heartbeat refreshes the
    busy entries; when it flips back to false the busy entries are removed
    immediately (rather than waiting for TTL) so a finished call clears
    the lock without delay. If the browser goes silent altogether the
    busy entries expire via the same TTL as presence.

    Deliberately DB-free (``CurrentUserId``, not ``CurrentUser``): this is
    the hottest endpoint on the API and its only work is a few Redis calls.
    ``db`` is a lazy session, touched only for an identity minted before
    identities were recorded (see :func:`_assert_owns_identities`).
    """
    identities = body.all_identities()
    if not identities:
        return {"ok": True, "count": 0}
    await _assert_owns_identities(identities, user_id, redis, db)
    await _register_presence(redis, *identities)
    if body.is_busy:
        await _register_busy(redis, *identities)
    else:
        await _deregister_busy(redis, *identities)
    return {"ok": True, "count": len(identities)}


@router.post("/offline")
async def voice_offline(
    body: VoicePresenceRequest,
    user_id: CurrentUserId,
    db: AsyncSessionDep,
    redis: Any = Depends(get_uc_redis),
) -> dict:
    """Explicitly remove Devices from the fan-out list.

    Called on clean unmount / Device teardown so a signed-off browser stops
    receiving call invites immediately instead of staying in the set until
    its TTL expires.  Accepts the same batched body as ``/heartbeat`` and is
    DB-free for the same reason.
    """
    identities = body.all_identities()
    if not identities:
        return {"ok": True, "count": 0}
    await _assert_owns_identities(identities, user_id, redis, db)
    await _deregister_presence(redis, *identities)
    return {"ok": True, "count": len(identities)}


def _is_ringcentral_call(data: dict) -> bool:
    """Did this call message come from RingCentral rather than Twilio?

    RingCentral's ingest stamps ``provider: "ringcentral"`` on every call
    message it creates; Twilio's stamps no provider. Which recording field is
    set cannot answer it: RingCentral keeps its recording in ``recording_url``,
    and so does a Twilio voicemail (``uc_calls._process_call_recording_async``).
    """
    return data.get("provider") == "ringcentral"


@router.get("/recording/{call_sid}")
async def get_call_recording(
    call_sid: str,
    request: Request,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Stream a call's recording to the browser.

    The Twilio dual-channel call recording, or — for a call nobody answered —
    the voicemail the caller left; a RingCentral call's recording goes through
    the RingCentral provider instead. Twilio's media URLs require HTTP Basic
    auth, which ``<audio src>`` can't send, so the SPA fetches this endpoint
    with a Bearer header and plays the bytes from an object URL.
    Authenticates the caller, verifies they can access the call's carrier, and
    proxies the WAV bytes from Twilio using server-side API-key credentials.
    """
    user = await authenticate_request(request)

    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    # Tenant isolation — primary-inbox messages (carrier_id IS NULL) are
    # gated by the residual super_admin/admin privilege; carrier-scoped
    # messages require explicit user_carrier_roles membership for every
    # user (no admin bypass per RBAC v2). Matches
    # uc_attachments.proxy_email_attachment.
    if message.carrier_id is None:
        if user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Per-role channel access: a role without the phone channel hears nothing.
    if not await message_viewable_by(main_db, user, message):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}

    # RingCentral path: the recording lives behind RC's media API and needs an
    # OAuth Bearer token (not Twilio Basic auth), so we proxy it through the RC
    # provider instead.
    if _is_ringcentral_call(data):
        if not data.get("recording_url"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return await _proxy_ringcentral_recording(db, message, data, call_sid)

    # A voicemail is left only on a call nobody answered, which has no call
    # recording, so the two never compete.
    recording_url = data.get("call_recording_url") or data.get("recording_url")
    if not recording_url:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # The URL is read off the message's attributes, which a message sent before
    # the send route refused these keys may have had written by its sender:
    # the credentials go to Twilio or nowhere.
    if not is_twilio_media_url(recording_url):
        logger.warning("twilio_recording_proxy_foreign_url", call_sid=call_sid)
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


async def _proxy_ringcentral_recording(
    db: AsyncSession,
    message: UcMessage,
    data: dict,
    call_sid: str,
) -> Response:
    """Stream a RingCentral recording to the browser via the RC provider.

    Resolves the message's inbox so the RC provider can mint the OAuth token,
    downloads the audio bytes, and returns them with the recording's stored
    media type. Tenant isolation is already enforced by the caller.
    """
    from src.services.unifiedchat_service.providers import (
        get_ringcentral_service_for_inbox,
    )

    recording_url = data.get("recording_url")
    inbox = await UcInbox.find(db, message.inbox_id) if message.inbox_id else None
    if inbox is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    try:
        service = get_ringcentral_service_for_inbox(inbox)
        audio = await service.fetch_recording_media(recording_url)
    except Exception as exc:  # noqa: BLE001 — upstream RC/network failure
        logger.warning(
            "ringcentral_recording_proxy_failed", call_sid=call_sid, error=str(exc)
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY) from None

    media_type = data.get("recording_content_type") or "audio/mpeg"
    return Response(
        content=audio,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.post("/calls/{call_sid}/answered", status_code=status.HTTP_204_NO_CONTENT)
async def mark_call_answered(
    call_sid: str,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
) -> None:
    """Assign the answering operator as a member of an inbound call's conversation.

    The browser POSTs this when it accepts an inbound call (``call.accept()``).
    Best-effort by design: an unknown ``call_sid`` (the inbound leg isn't
    indexed yet, or this is an outbound leg already credited to its sender) is a
    silent no-op so the accept UX is never blocked. Access mirrors the
    transcribe/switch routes (carrier membership, then the phone channel) — a
    user who can't see the call gets a no-op too.
    """
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        return

    if message.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            return
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            return
    # Per-role channel access: a role without the phone channel joins nothing.
    if not await message_viewable_by(main_db, current_user, message):
        return

    # Only inbound calls credit their answerer; outbound legs are already
    # credited to the user who placed them via the message builder.
    data = (message.content_attributes or {}).get("data") or {}
    if (data.get("call_direction") or "").lower() != "inbound":
        return

    await add_member(db, message.conversation_id, current_user.id)
    logger.info(
        "call_answered_member_added",
        call_sid=call_sid,
        conversation_id=message.conversation_id,
        user_id=current_user.id,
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

    if message.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Per-role channel access: the call's content is the phone channel's.
    if not await message_viewable_by(main_db, current_user, message):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}
    # What is transcribed here is the call itself: Twilio's dual-channel call
    # recording (``call_recording_url``, with a VI-eligible
    # ``call_recording_sid``) or RingCentral's (``recording_url``, its media
    # ``contentUri``). A Twilio voicemail also sits in ``recording_url`` but is
    # not a call recording — Voice Intelligence has nothing to reference it by.
    is_ringcentral = _is_ringcentral_call(data)
    call_recording = (
        data.get("recording_url") if is_ringcentral else data.get("call_recording_url")
    )
    if not call_recording:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This call has a voicemail, not a call recording to transcribe."
                if data.get("recording_url")
                else "No call recording is attached to this call yet."
            ),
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

    # RingCentral has no Voice Intelligence equivalent — transcribe the
    # recording audio with Gemini instead (the task downloads the media via
    # the RC provider). Twilio keeps its out-of-band VI pipeline.
    task_name = (
        "src.workers.tasks.uc_calls.process_ringcentral_call_transcription"
        if is_ringcentral
        else "src.workers.tasks.uc_calls.process_call_transcription"
    )
    celery_app.send_task(task_name, args=[{"CallSid": call_sid}])
    logger.info(
        "call_transcription_triggered",
        call_sid=call_sid,
        user_id=current_user.id,
        regenerate=regenerate,
        provider="ringcentral" if is_ringcentral else "twilio",
    )
    return {"ok": True, "call_sid": call_sid, "transcript_status": "queued"}


class CallSummaryTriggerResponse(BaseModel):
    """Outcome of ``POST /calls/{call_sid}/summarize``.

    ``summary_status`` reports the post-call state of the summary
    pipeline: ``queued`` if a fresh task was just enqueued, ``processing``
    if a prior task is still in flight, or ``ready`` if a cached summary
    is already attached. The latter two are idempotent skips.
    """

    ok: bool
    call_sid: str
    summary_status: Literal["queued", "processing", "ready"]


@router.post(
    "/calls/{call_sid}/summarize",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=CallSummaryTriggerResponse,
)
async def trigger_call_summary(
    call_sid: str,
    current_user: CurrentUser,
    regenerate: bool = Query(default=False),
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
):
    """Enqueue AI-summary generation for a call whose transcript is ready.

    Fires on-demand when an operator opens the Call Summary tab — the
    transcript itself auto-runs when Twilio finishes the recording, but the
    summary's Gemini cost is only paid when the operator actually looks at it.

    Returns ``409`` if the transcript isn't ready yet (no dialogue to feed
    the model). Idempotent for in-flight or completed summaries unless
    ``regenerate=true`` is passed — used by the retry button after a
    summary-generation failure.
    """
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    if message.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Per-role channel access: the call's content is the phone channel's.
    if not await message_viewable_by(main_db, current_user, message):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}
    transcript = data.get("transcript") or {}
    if (
        transcript.get("status") != "ready"
        or not (transcript.get("dialogue") or "").strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Transcript is not ready yet — wait for transcription to finish.",
        )

    summary = data.get("summary") or {}
    summary_status = summary.get("status")
    if not regenerate:
        if summary_status == "ready":
            logger.info(
                "call_summary_skipped_cached",
                call_sid=call_sid,
                user_id=current_user.id,
            )
            return {"ok": True, "call_sid": call_sid, "summary_status": "ready"}
        if summary_status == "processing":
            logger.info(
                "call_summary_skipped_in_flight",
                call_sid=call_sid,
                user_id=current_user.id,
            )
            return {
                "ok": True,
                "call_sid": call_sid,
                "summary_status": "processing",
            }

    celery_app.send_task(
        "src.workers.tasks.uc_calls.process_call_summary",
        args=[{"CallSid": call_sid}],
    )
    logger.info(
        "call_summary_triggered",
        call_sid=call_sid,
        user_id=current_user.id,
        regenerate=regenerate,
    )
    return {"ok": True, "call_sid": call_sid, "summary_status": "queued"}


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

    if message.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Per-role channel access: the call's content is the phone channel's.
    if not await message_viewable_by(main_db, current_user, message):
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
            "inbox_id": message.inbox_id,
            "channel_type": message.channel_type,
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


class SwitchCallResponse(BaseModel):
    """Result of a successful switch.

    ``fanout_size`` is the number of ``<Client>`` legs Twilio is now
    ringing after the redirect — useful to log/toast on the caller side
    so the operator who initiated the switch knows how many coworkers
    were re-rung.
    """

    ok: bool
    call_sid: str
    fanout_size: int


class SwitchCandidatesDebug(BaseModel):
    """Step-by-step breakdown of the candidate-filter pipeline.

    Only populated when the request includes ``?debug=true``. Exposed
    so operators can diagnose "count: 0" without needing server-log
    access — the field names mirror the filters in
    ``select_fanout_identities`` so it's immediately obvious which
    filter dropped people.
    """

    online_total: int
    online_in_allowed_inbox: int
    other_users_in_inbox: list[int]
    busy_user_ids: list[int]
    other_users_not_busy: list[int]
    allowed_inbox_ids: list[int]


class SwitchCandidatesResponse(BaseModel):
    """Number of operators that could currently pick up the call if
    switched out of it.

    The modal fetches this once the call is in-progress to decide
    whether to render the Switch button. Live online state can drift
    between fetch and click, so the actual switch endpoint still
    validates and may return 409 even after this returns ``count>0``.
    """

    call_sid: str
    count: int
    debug: SwitchCandidatesDebug | None = None


_TERMINAL_CALL_STATUSES = {"completed", "failed", "busy", "canceled", "no-answer"}


async def _load_switchable_call(
    db: AsyncSession,
    main_db: AsyncSession,
    call_sid: str,
    current_user: Any,
    *,
    require_in_progress: bool = True,
) -> tuple[UcMessage, UcInbox]:
    """Common load + auth + state validation for the switch endpoints.

    Returns the call's message and the inbox it lives on, or raises
    HTTPException with the appropriate status:
      - 404 if no message with that CallSid is visible to the user (outside
        their carriers, or on the phone channel their role does not hold),
      - 409 if the call isn't an inbound voice call, or (when
        ``require_in_progress=True``) isn't currently bridged.

    ``require_in_progress`` is True for the POST switch endpoint — you
    can only redirect a leg that's actually bridged. The GET candidates
    endpoint passes False because there's a ~1-2 s lag between the user
    accepting on the SDK side and Twilio's CallStatus webhook updating
    ``data["status"]`` to ``"in-progress"`` server-side; if the frontend
    fetches in that window we'd return 409 and the button would never
    show. Non-terminal is sufficient for the count to be meaningful.
    """
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    message = result.first()
    if not message:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    # Tenant isolation — same pattern as the recording / transcribe routes.
    if message.carrier_id is None:
        if current_user.role not in (SystemRoleEnum.super_admin, SystemRoleEnum.admin):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    else:
        membership = await main_db.exec(
            select(UserCarrierRole.carrier_id).where(
                UserCarrierRole.user_id == current_user.id,
                UserCarrierRole.carrier_id == message.carrier_id,
            )
        )
        if membership.first() is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    # Per-role channel access, as the recording / transcribe routes apply it.
    if not await message_viewable_by(main_db, current_user, message):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)

    data = (message.content_attributes or {}).get("data") or {}
    if (data.get("call_direction") or "").lower() != "inbound":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Switch is only supported on inbound calls.",
        )
    call_status_value = (data.get("status") or "").lower()
    if require_in_progress:
        if call_status_value not in ("in-progress", "answered"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Switch is only supported while the call is in progress.",
            )
    else:
        # Looser check for the candidates endpoint — any non-terminal
        # inbound call is fair game.
        if call_status_value in _TERMINAL_CALL_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Call has already ended.",
            )

    if not message.inbox_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Call has no associated inbox.",
        )
    inbox = await UcInbox.find(db, message.inbox_id)
    if inbox is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return message, inbox


@router.get(
    "/calls/{call_sid}/switch-candidates",
    response_model=SwitchCandidatesResponse,
)
async def list_switch_candidates(
    call_sid: str,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
    redis: Any = Depends(get_uc_redis),
    debug: bool = Query(default=False),
):
    """Return the number of operators eligible to take over this call.

    Drives the visibility of the modal's Switch button. Excludes the
    caller themselves from the count — a user can't switch a call to
    themselves. The actual switch endpoint applies the same rules at
    redirect time, so ``count > 0`` here is necessary but not strictly
    sufficient (online state can flip between calls).

    Allows the call to be in *any* non-terminal state — see the comment
    on ``_load_switchable_call`` for why the strict "in-progress" check
    isn't applied here.

    Pass ``?debug=true`` to get the step-by-step filter breakdown back
    in the response. Useful when count is 0 and you want to see which
    filter (allowed-inbox, busy-flag, user-exclusion) dropped the
    other operators.
    """
    message, inbox = await _load_switchable_call(
        db, main_db, call_sid, current_user, require_in_progress=False
    )
    conversation = (
        await UcConversation.find(db, message.conversation_id)
        if message.conversation_id
        else None
    )
    count, debug_info = await count_switch_candidates(
        db,
        redis=redis,
        record_inbox=inbox,
        conversation=conversation,
        exclude_user_id=current_user.id,
    )
    return SwitchCandidatesResponse(
        call_sid=call_sid,
        count=count,
        debug=SwitchCandidatesDebug(**debug_info) if debug else None,
    )


@router.post("/calls/{call_sid}/switch", response_model=SwitchCallResponse)
async def switch_call(
    call_sid: str,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
    main_db: AsyncSession = Depends(get_db),
    redis: Any = Depends(get_uc_redis),
    dispatcher=Depends(get_uc_dispatcher),
):
    """Redirect the active call's parent leg to a fresh fan-out that
    excludes the current operator, effectively transferring the call
    back to the rest of the audience.

    Flow:
      1. Validate the caller can see this call and it's an inbound
         call currently in progress.
      2. Re-resolve the same audience the initial /voice fan-out used
         (called inbox + any carrier system-default inboxes whose
         carrier has claimed the caller). Drop the requesting user
         from the eligible pool.
      3. ``Calls(sid).update(twiml=...)`` to a fresh
         ``<Dial><Client>…</Client></Dial>`` re-rings the remaining
         operators. Twilio drops the current bridged child leg as a
         side effect, so the requesting user's browser sees a
         ``disconnect`` event without us having to hang up explicitly.
      4. Stamp the switch event onto ``message.content_attributes.data``
         for audit/UI, and dispatch a ``CALL_STATUS_UPDATED`` event
         (carrying ``switched_by_user_id``) so other operators' modals
         re-open from the WS just like an original inbound ring.

    Returns 409 when no other operator is available to take the call
    (caller stays in the bridge) or the call isn't in a switchable
    state. Returns 502 if the Twilio call.update() call fails — the
    local DB state isn't mutated in that case so the operator can
    retry.

    State check is intentionally loose (non-terminal, not strictly
    in-progress). The backend's stored ``data.status`` is updated by
    Twilio's status webhook → Celery pipeline, which lags the SDK
    accept by 1-2 s. The candidates endpoint gates visibility of the
    button on the SDK actually having a bridged call, so if we got
    here the call IS bridged on Twilio's side — even if the DB
    hasn't caught up to ``in-progress`` yet, ``Calls.update(twiml=...)``
    will succeed.
    """
    message, inbox = await _load_switchable_call(
        db, main_db, call_sid, current_user, require_in_progress=False
    )
    conversation = (
        await UcConversation.find(db, message.conversation_id)
        if message.conversation_id
        else None
    )

    (
        allowed_inbox_ids,
        audience_carrier_ids,
        audience_inbox_ids,
    ) = await resolve_call_audience(db, record_inbox=inbox, conversation=conversation)

    online = await drop_non_member_identities(db, await get_online_operators(redis))
    busy_user_ids = await get_busy_user_ids(redis)
    # Strip *all* of the current user's identities from busy too — they're
    # the one bridged into the leg we're about to redirect, so their busy
    # flag is expected. Excluding by user_id below is what actually drops
    # them from the new fan-out.
    fanout = select_fanout_identities(
        online=online,
        busy_user_ids=busy_user_ids,
        allowed_inbox_ids=allowed_inbox_ids,
        audience_inbox_ids=audience_inbox_ids,
        record_inbox_id=inbox.id,
        exclude_user_ids={current_user.id},
    )
    if not fanout:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No other operators are available to take this call.",
        )

    # Voice transport may live on a different inbox than the one the call
    # records against — a carrier inbox with
    # ``channel_defaults.phone.use_system_default=True`` records the
    # conversation on itself but routes the call through the platform
    # primary's Twilio account. The credentials we need to call
    # ``Calls.update()`` are the transport inbox's, not the record
    # inbox's. Matches the pattern in /tokens and InitiateCallService.
    try:
        transport_inbox = await resolve_transport_inbox(db, inbox, "phone")
    except HTTPException:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice transport for this inbox is not provisioned.",
        ) from None
    twilio_client = build_twilio_client_for_inbox(transport_inbox)
    if twilio_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Twilio credentials are not configured for this inbox.",
        )

    # Build the same TwiML shape the inbound /voice webhook generates for
    # the initial ring — voicemail action so an unanswered re-ring drops
    # to voicemail just like the original, and dual-channel recording
    # status callback so the new bridge keeps recording.
    base = (settings.API_BASE_URL or "").rstrip("/")
    voicemail_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/voicemail" if base else None
    )
    call_recording_action = (
        f"{base}/api/v1/unifiedchat/webhooks/calls/voice/call-recorded"
        if base
        else None
    )
    vr = VoiceResponse()
    dial_kwargs: dict[str, Any] = {"timeout": 25, "answer_on_bridge": True}
    if voicemail_action:
        dial_kwargs["action"] = voicemail_action
    if call_recording_action:
        dial_kwargs.update(
            record="record-from-answer-dual",
            recording_status_callback=call_recording_action,
            recording_status_callback_event="completed",
        )
    dial = vr.dial(**dial_kwargs)
    for identity in fanout:
        dial.client(identity)
    twiml_str = str(vr)

    try:
        await asyncio.to_thread(
            lambda: twilio_client.calls(call_sid).update(twiml=twiml_str)
        )
    except Exception as exc:  # noqa: BLE001 — surface Twilio failures to caller
        logger.exception("twilio_call_switch_failed", call_sid=call_sid, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to redirect call via Twilio.",
        ) from None

    now_iso = datetime.now(UTC).isoformat()
    attrs = dict(message.content_attributes or {})
    data = dict(attrs.get("data") or {})
    history = list(data.get("switch_history") or [])
    history.append(
        {
            "from_user_id": current_user.id,
            "at": now_iso,
            "fanout_size": len(fanout),
        }
    )
    data["switch_history"] = history
    data["switched_by_user_id"] = current_user.id
    data["switched_at"] = now_iso
    # Flip the cached status back to ringing so a refresh of the
    # candidates count reflects the new state (in-progress → ringing).
    data["status"] = "ringing"
    attrs["data"] = data
    message.content_attributes = attrs
    flag_modified(message, "content_attributes")
    await message.save(db)

    contact = (
        await UcContact.find(db, message.contact_id) if message.contact_id else None
    )

    event: dict = {
        "carrier_id": message.carrier_id,
        "inbox_id": message.inbox_id,
        "conversation_id": message.conversation_id,
        "message_id": message.id,
        "event": UcEventType.CALL_STATUS_UPDATED.value,
        "call_sid": call_sid,
        "call_status": "ringing",
        "call_direction": "inbound",
        "from": data.get("from"),
        "to": data.get("to"),
        "contact_name": contact.name if contact else None,
        "contact_phone": contact.phone_number if contact else None,
        "call_duration": data.get("call_duration"),
        # Lets the initiating operator's frontend distinguish this
        # ringing event from an unrelated re-ring of a different call —
        # they should *close* their modal rather than reopen it.
        "switched_by_user_id": current_user.id,
    }
    if audience_carrier_ids:
        event["audience_carrier_ids"] = audience_carrier_ids
    await dispatcher.dispatch(UcEventType.CALL_STATUS_UPDATED, event)

    logger.info(
        "twilio_call_switched",
        call_sid=call_sid,
        switched_by_user_id=current_user.id,
        fanout_size=len(fanout),
        fanout_identities=fanout,
    )

    return SwitchCallResponse(ok=True, call_sid=call_sid, fanout_size=len(fanout))
