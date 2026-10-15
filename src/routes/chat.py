"""Chat endpoints for the web AI assistant.

Routes (canonical, user-scoped; the carrier is conversation state, see below).
The messages endpoint returns, per assistant message, ``attachments`` (files),
``action_cards``, ``carrier_switches`` (``[{id, name}]``, in turn order) and
``guides`` (the ``data-guide`` payloads); the last two are stored in the row's
``attachments`` like the cards and split out on read.

  POST   /api/v1/chat/conversations                      (optional ``carrier_id`` hint)
  GET    /api/v1/chat/conversations                      (all the user's carriers)
  GET    /api/v1/chat/conversations/{conversation_id}
  GET    /api/v1/chat/conversations/{conversation_id}/messages
  POST   /api/v1/chat/conversations/{conversation_id}/stream
  POST   /api/v1/chat/conversations/{conversation_id}/stop  (204)
  DELETE /api/v1/chat/conversations/{conversation_id}

Aliases for one release (same handlers' contract; the path carrier is a
membership check and, on create / list, a hint / filter -- never an ownership
test on the conversation):
  POST|GET /api/v1/carriers/{client_id}/chat/conversations
  GET|DELETE /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}
  GET    /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}/messages
  POST   /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}/stream
  POST   /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}/stop  (204)

  GET    /api/v1/chat/models
  GET    /api/v1/users/me/chat-preferences
  PATCH  /api/v1/users/me/chat-preferences

Routes are always registered but feature-gated at request time via the
``require_chat_enabled`` dependency.  When APP_CHAT_ENABLED=False the
dependency raises HTTP 404 so the feature is invisible to clients.
Registering unconditionally is necessary so that the routes exist in the test
application instance (which is created at import time before test fixtures
can override settings).

A turn is ``fleetmule_agents.Molly`` (one per process, ``services/chat/molly.py``):
``open_web_stream`` -> ``StreamingResponse``. Credit check, history, files,
retries, usage limits, cost and usage rows are the facade's, and so is the stream
(task, queue, ack/keepalive, disconnect, Stop, screening, Vercel AI encoding);
this module is auth, the 404/409/429/503 checks, the run claim and the rows a
turn leaves (``TurnRecorder``'s ``on_done`` / ``on_failed`` hooks).

Concurrency across requests is N conversations, not N runs per conversation:
a ``/stream`` on a conversation whose previous turn is still running is
answered 409 (see ``_ConversationRunRegistry``: a Redis claim, so it holds across
API tasks).  A conversation is only ever
addressed by the id in the path — there is no id-less stream route and no
"most recent conversation" fallback on the server; that selection is the
client's. ``POST .../conversations`` inserts a fresh row, except that a user's
newest non-archived conversation with no messages is reused (title, carrier and
``updated_at`` refreshed) instead of piling up one empty row per ``/chat`` visit;
the response is the same shape either way, always 201.

The carrier is the conversation's state, not the URL's: ``chat_conversations.client_id``
is the carrier Molly is working in, ``carrier_confirmed_at`` when the user last
named it. ``_build_deps`` restores both each turn (and picks a start carrier for an older
conversation that has none), ``use_carrier`` may move it mid-turn, and
``TurnRecorder`` writes the carrier the turn ended in back to the row.

Contract: a conversation is created already carrying its start carrier, so the
create and read responses show ``carrier_id`` / ``carrier_name`` /
``carrier_confirmed`` before the first reply. Resolution at create time: the
``carrier_id`` hint (confirmed); else the user's only carrier (confirmed); else
the carrier of their most recently active conversation (stored, NOT confirmed --
``carrier_confirmed_at`` stays NULL, so the first write still asks once); else
none. Rows created before this change keep ``client_id`` NULL and are resolved
at turn time by ``_resolve_turn_carrier`` exactly as before.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.models.user_chat_preference import UserChatPreference
from fleetmule_core.services.chat import history_key
from fleetmule_core.services.chat.chat_service import ChatService
from fleetmule_core.services.chat.models_registry import get_model_info
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

import src.settings as _settings_module
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.services.chat.attachments import (
    ChatFileOffer,
    build_chat_file_offers,
    persist_chat_file_offers,
)
from src.services.chat.wire import (
    ACTION_CARD_KIND,
    CARRIER_SWITCH_KIND,
    GUIDE_KIND,
    LEGACY_SUGGESTED_ACTIONS_KIND,
    TURN_ENTRY_KIND,
)
from src.settings.chat import CHAT_MAX_FILES_PER_TURN
from src.utils.filenames import is_inline_unsafe

if TYPE_CHECKING:
    from fleetmule_agents import WebStream

logger = structlog.get_logger(__name__)

#: Idle seconds before the stream sends a ``: keepalive`` comment. Well below
#: common ALB/CloudFront idle-timeout defaults (60s); agents' default is 15.
_KEEPALIVE_INTERVAL_SECONDS = 10.0

#: conversation id -> its running web stream (this process), for the explicit Stop
#: and for "is a turn running here". Removed when the turn ends.
_live_streams: dict[UUID, WebStream] = {}


def _stop_conversation_turn(conversation_id: UUID) -> bool:
    """Cancel the conversation's running turn (this process). Idempotent."""
    stream = _live_streams.get(conversation_id)
    if stream is None or not stream.cancel():
        return False
    logger.info("chat_turn_stopped", conversation_id=str(conversation_id))
    return True


# ── Per-conversation run guard ────────────────────────────────────────────────
#
# One conversation, one live run. A turn's history is a snapshot that the next
# turn builds on, so two overlapping streams on one conversation would each start
# from a history that lacks the other's turn and one of them would be lost. QA
# sweep gs-e2e-6 hit exactly this: two browser sessions of one user landed on the
# same conversation and the second ``/stream`` was accepted seven seconds into the
# first. The second caller gets 409 instead. Queueing was rejected: it would pin
# an HTTP connection for the whole of a turn the caller cannot see, while the web
# client already serialises turns per tab and can render a 409.
#
# The claim is a Redis ``SET NX EX`` (production runs several API tasks behind a
# load balancer, so a process-local registry only guards one of them). Its TTL is
# short and renewed (owner-checked) while the run lives, so a killed task frees the
# conversation within a minute instead of never. Redis unset, slow or unreachable
# falls back to this process's own registry, which is how the API treats Redis
# elsewhere (a fail-open lock beats a chat that is down): the client has short
# connect/socket timeouts and the whole acquire is capped, so a black-holed
# endpoint never hangs ``/stream``.

_STREAM_CONFLICT_DETAIL = (
    "A response is already streaming in this conversation. "
    "Wait for it to finish before sending another message."
)

#: How long a claim lives without being renewed, and how often a live run renews
#: (TTL >= 3x the interval, so two missed renewals still keep the claim).
_RUN_CLAIM_TTL_SECONDS = 60
_RUN_CLAIM_RENEW_SECONDS = 20
#: Connect / socket timeout of the claim's Redis client, and the cap on one
#: acquire (the client's own retries included).
_RUN_CLAIM_REDIS_TIMEOUT_SECONDS = 2
_RUN_CLAIM_ACQUIRE_TIMEOUT_SECONDS = 4
#: Delete the key only if this claim still holds it.
_RELEASE_IF_OWNER = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)
#: Extend the key only if this claim still holds it.
_RENEW_IF_OWNER = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end"
)
#: Release tasks in flight (a task with no reference can be collected).
_claim_tasks: set[asyncio.Task[None]] = set()
#: One client per (URL, event loop), shared by every claim; never closed per claim.
_shared_redis: tuple[str, asyncio.AbstractEventLoop, Any] | None = None


def _run_claim_key(conversation_id: UUID) -> str:
    return f"chat:run:{conversation_id}"


def _claim_redis(redis_url: str) -> Any:
    """The shared Redis client of the run claims, with short timeouts."""
    global _shared_redis
    from redis.asyncio import Redis as AsyncRedis  # noqa: PLC0415

    loop = asyncio.get_running_loop()
    cached = _shared_redis
    if cached is not None and cached[0] == redis_url and cached[1] is loop:
        return cached[2]
    client = AsyncRedis.from_url(
        redis_url,
        socket_connect_timeout=_RUN_CLAIM_REDIS_TIMEOUT_SECONDS,
        socket_timeout=_RUN_CLAIM_REDIS_TIMEOUT_SECONDS,
    )
    _shared_redis = (redis_url, loop, client)
    return client


# ── Cross-process Stop ────────────────────────────────────────────────────────
#
# A Stop can land on a different API task than the one running the turn. When
# this process has no live stream for the conversation, the request leaves a
# short-lived ``chat:stop:{id}`` key in Redis; the owning task polls for it while
# the turn streams and cancels through the same ``stream.cancel()``. Redis unset
# or unreachable keeps the process-local behaviour.

_STOP_KEY_TTL_SECONDS = 30
_STOP_POLL_SECONDS = 1.5
_stop_watchers: set[asyncio.Task[None]] = set()


def _stop_key(conversation_id: UUID) -> str:
    return f"chat:stop:{conversation_id}"


def _stop_redis() -> Any | None:
    redis_url = _settings_module.get_settings().REDIS_URL
    return _claim_redis(redis_url) if redis_url else None


async def _request_stop(conversation_id: UUID) -> None:
    """Stop the conversation's turn here, or ask the task that runs it to."""
    if _stop_conversation_turn(conversation_id):
        return
    try:
        client = _stop_redis()
        if client is not None:
            await asyncio.wait_for(
                client.set(_stop_key(conversation_id), "1", ex=_STOP_KEY_TTL_SECONDS),
                timeout=_RUN_CLAIM_ACQUIRE_TIMEOUT_SECONDS,
            )
    except Exception:
        logger.debug("chat_stop_flag_failed", exc_info=True)


async def _watch_for_stop(conversation_id: UUID, stream: WebStream) -> None:
    """Cancel *stream* when another task leaves a stop flag for it."""
    key = _stop_key(conversation_id)
    try:
        client = _stop_redis()
        if client is None:
            return
        # A flag left while nothing ran must not stop this new turn.
        await client.delete(key)
    except Exception:
        logger.debug("chat_stop_watch_unavailable", exc_info=True)
        return
    while True:
        await asyncio.sleep(_STOP_POLL_SECONDS)
        try:
            if await client.delete(key):
                if stream.cancel():
                    logger.info(
                        "chat_turn_stopped", conversation_id=str(conversation_id)
                    )
                return
        except Exception:
            logger.debug("chat_stop_poll_failed", exc_info=True)


def _start_stop_watcher(conversation_id: UUID, stream: WebStream) -> asyncio.Task[None]:
    task = asyncio.create_task(_watch_for_stop(conversation_id, stream))
    _stop_watchers.add(task)
    task.add_done_callback(_stop_watchers.discard)
    return task


class _RunClaim:
    """Ownership of one conversation's live run. ``release`` is idempotent."""

    __slots__ = (
        "_redis",
        "_registry",
        "_released",
        "_renewer",
        "_token",
        "conversation_id",
    )

    def __init__(
        self, conversation_id: UUID, registry: _ConversationRunRegistry
    ) -> None:
        self.conversation_id = conversation_id
        self._registry = registry
        self._released = False
        self._redis: Any = None
        self._renewer: asyncio.Task[None] | None = None
        self._token = uuid.uuid4().hex

    async def _acquire_remote(self) -> bool:
        """Take the Redis claim. ``False`` only when another task holds it."""
        redis_url = _settings_module.get_settings().REDIS_URL
        if not redis_url:
            return True
        try:
            client = _claim_redis(redis_url)
            # Remembered before the SET: a cancel while it is in flight may have
            # landed it, and ``abandon`` must then clear the key.
            self._redis = client
            took = await asyncio.wait_for(
                client.set(
                    _run_claim_key(self.conversation_id),
                    self._token,
                    nx=True,
                    ex=_RUN_CLAIM_TTL_SECONDS,
                ),
                timeout=_RUN_CLAIM_ACQUIRE_TIMEOUT_SECONDS,
            )
        except Exception:  # includes TimeoutError and connection errors
            logger.warning("chat_run_claim_redis_unavailable", exc_info=True)
            # A timed-out SET may still have landed: clear it if it is ours.
            self.abandon()
            return True  # this process's registry still guards this process
        if not took:
            self._redis = None
            return False
        self._renewer = asyncio.create_task(self._renew())
        return True

    async def _renew(self) -> None:
        key = _run_claim_key(self.conversation_id)
        while True:
            await asyncio.sleep(_RUN_CLAIM_RENEW_SECONDS)
            try:
                await self._redis.eval(
                    _RENEW_IF_OWNER,
                    1,
                    key,
                    self._token,
                    _RUN_CLAIM_TTL_SECONDS * 1000,
                )
            except Exception:
                logger.debug("chat_run_claim_renew_failed", exc_info=True)

    async def _release_remote(
        self, client: Any, renewer: asyncio.Task[None] | None
    ) -> None:
        if renewer is not None:
            renewer.cancel()
        try:
            await asyncio.wait_for(
                client.eval(
                    _RELEASE_IF_OWNER,
                    1,
                    _run_claim_key(self.conversation_id),
                    self._token,
                ),
                timeout=_RUN_CLAIM_ACQUIRE_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.debug("chat_run_claim_release_failed", exc_info=True)

    def _release_in_background(self) -> None:
        client, renewer = self._redis, self._renewer
        self._redis = self._renewer = None
        if client is None:
            return
        try:
            task = asyncio.get_running_loop().create_task(
                self._release_remote(client, renewer)
            )
        except RuntimeError:  # no loop: the TTL frees the key
            if renewer is not None:
                renewer.cancel()
            return
        _claim_tasks.add(task)
        task.add_done_callback(_claim_tasks.discard)

    def abandon(self) -> None:
        """Best-effort owner-checked release of a key an interrupted or timed-out
        acquire may have written. Does not touch the local registry."""
        self._release_in_background()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._registry._drop(self)
        self._release_in_background()


class _ConversationRunRegistry:
    """Which conversations have a run in flight: here, and on any API task.

    The local check and insert have no await between them, so two requests of
    this process cannot both win; the Redis claim settles it across processes.
    """

    def __init__(self) -> None:
        self._active: dict[UUID, _RunClaim] = {}

    async def claim(self, conversation_id: UUID) -> _RunClaim | None:
        """Take the conversation's slot, or ``None`` if a run already holds it."""
        if conversation_id in self._active:
            return None
        claim = _RunClaim(conversation_id, self)
        self._active[conversation_id] = claim
        try:
            held_elsewhere = not await claim._acquire_remote()
        except BaseException:
            self._drop(claim)
            claim.abandon()  # a cancelled SET may have landed
            raise
        if held_elsewhere:
            self._drop(claim)
            return None
        return claim

    def is_active(self, conversation_id: UUID) -> bool:
        return conversation_id in self._active

    def _drop(self, claim: _RunClaim) -> None:
        # Only the claim holding the slot may free it: a late release from a
        # finished run must not evict the run that has since replaced it.
        if self._active.get(claim.conversation_id) is claim:
            del self._active[claim.conversation_id]


_active_runs = _ConversationRunRegistry()


async def _claim_conversation_run(conversation_id: UUID) -> _RunClaim:
    """Claim the conversation for this request or raise 409.

    Call after the ownership check (a non-owner keeps seeing 404, never a
    hint that someone is streaming) and before the user's row is stored (a
    rejected turn must leave no user message behind).
    """
    claim = await _active_runs.claim(conversation_id)
    if claim is None:
        logger.warning("chat_stream_conflict", conversation_id=str(conversation_id))
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_STREAM_CONFLICT_DETAIL,
        )
    return claim


# Short-lived: the transcript is re-fetched on every page load, so a link only
# has to outlive the render that used it. Anything longer widens the window in
# which a leaked URL is still usable.
_ATTACHMENT_URL_TTL_SECONDS = 900


def _with_attachment_urls(
    attachments: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Add a short-lived ``url`` to persisted attachments that only have a key.

    A user-uploaded file reaches the browser twice. On the turn it is sent, the
    optimistic message still holds the AI SDK's base64 data URL, so an image
    renders inline. After a refresh that is gone and only the stored row
    remains — ``filename``/``mediaType``/``s3_key`` and no ``url`` — so the UI
    fell back to a filename tile and the preview silently disappeared.

    Signing on read rather than storing a URL keeps the link short-lived and
    means nothing has to be re-signed or invalidated when it expires.

    Assistant-delivered attachments already carry their own ``url`` and are
    left untouched.
    """
    if not attachments:
        return attachments

    # Built lazily and inside the guard: ``S3Service.__init__`` makes a real
    # ``head_bucket`` call, so a credentials or reachability failure raises
    # here — and ``NoCredentialsError`` is not a ``ClientError``. Constructing
    # it above the try would 500 the whole transcript on exactly the failure
    # this function promises to survive.
    s3 = None
    out: list[dict[str, Any]] = []
    for att in attachments:
        item = dict(att)
        s3_key = item.get("s3_key")
        if item.get("url") or not s3_key:
            out.append(item)
            continue

        # Prefer the type the object was actually stored with; ``mediaType`` is
        # the client's claim at upload time.
        mime = item.get("stored_mime") or item.get("mediaType")
        try:
            if s3 is None:
                s3 = get_s3_service()
            item["url"] = s3.get_presigned_download_url(
                s3_key,
                expiration=_ATTACHMENT_URL_TTL_SECONDS,
                # The sanitized name written at upload; the browser-declared
                # one can carry a quote or control char and yield a malformed
                # Content-Disposition (S3 400s, dead link).
                filename=item.get("stored_filename") or item.get("filename"),
                content_type=mime,
                # Markup served inline is stored XSS, and an unknown type gets
                # content-sniffed — `is_inline_unsafe` treats both as unsafe.
                # Images fall through to `inline` so they can render in an
                # <img>; everything else downloads.
                disposition="attachment" if is_inline_unsafe(mime) else "inline",
            )
        except Exception:
            # A transcript that renders without previews beats one that 500s.
            logger.warning(
                "chat_attachment_presign_failed", s3_key=s3_key, exc_info=True
            )
            item["url"] = None
        out.append(item)

    return out


# ── Feature-gate dependency ───────────────────────────────────────────────────


def require_chat_enabled() -> None:
    """Raise 404 when APP_CHAT_ENABLED=False.

    Applied as a router-level dependency so every chat endpoint is gated.
    Uses ``_settings_module.get_settings()`` rather than the module-level
    ``get_settings`` reference so that test fixtures that monkey-patch
    ``src.settings.get_settings`` are respected correctly.
    """
    if not _settings_module.get_settings().CHAT_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat feature is not enabled",
        )


def _require_agents_configured() -> None:
    """Raise 503 when the fleetmule_agents package failed to configure at
    startup. Used ONLY by the streaming endpoint — every other chat endpoint
    is pure CRUD against local tables and does not need the agents package.
    """
    # Lazy import to avoid a circular dependency between routes and main.
    from src.agents_setup import is_agents_configured  # noqa: PLC0415

    if not is_agents_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat feature is temporarily unavailable",
        )


_chat_gate = [Depends(require_chat_enabled)]

# ── Conversation router (client-scoped) ──────────────────────────────────────
conversation_router = APIRouter(dependencies=_chat_gate)

# ── Global chat router (not client-scoped) ───────────────────────────────────
global_chat_router = APIRouter(dependencies=_chat_gate)

# ── Global conversation router (admin-only, not client-scoped) ───────────────
global_conversation_router = APIRouter(dependencies=_chat_gate)

# ── User preferences router ───────────────────────────────────────────────────
preferences_router = APIRouter(dependencies=_chat_gate)


# ── Request / response schemas ────────────────────────────────────────────────


class ConversationCreate(BaseModel):
    title: str | None = None


class ConversationRename(BaseModel):
    """Body of ``PATCH .../conversations/{id}``: trimmed, 1-120 characters."""

    model_config = ConfigDict(extra="ignore")

    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
    ]


class _CarrierFields(BaseModel):
    """The carrier a conversation is working in, as the web badge reads it.

    ``carrier_id`` / ``carrier_name`` are ``None`` until a carrier is known (and
    when the user no longer belongs to the stored one). ``carrier_confirmed`` is
    whether writes may go ahead without asking which company: the user named it
    within the confirmation window, or it is their only one.
    """

    carrier_id: int | None = None
    carrier_name: str | None = None
    carrier_confirmed: bool = False
    carrier_confirmed_at: datetime | None = None


class ConversationRead(_CarrierFields):
    id: UUID
    #: The title it was given, else the start of the first thing the user
    #: asked — the web client never names a conversation, so without the
    #: fallback every row in the history list read "Untitled".
    title: str | None
    model_spec: str | None
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime | None
    #: When its newest message was written — what the history list sorts by.
    #: ``updated_at`` moves only when the model changes, so it cannot.
    last_message_at: datetime | None = None


class MessageRead(BaseModel):
    id: UUID
    conversation_id: UUID
    role: str
    content: str
    tool_name: str | None
    model_spec: str | None
    input_tokens: int | None
    output_tokens: int | None
    created_at: datetime
    attachments: list[dict[str, Any]] | None = None
    #: Approval cards for what Molly asked a person to decide in this turn.
    action_cards: list[dict[str, Any]] | None = None
    #: Carrier switches Molly made in this turn, in order (``{id, name}``).
    carrier_switches: list[dict[str, Any]] | None = None
    #: Guide cards shown in this turn (the ``data-guide`` chunk's payload).
    guides: list[dict[str, Any]] | None = None


def _message_read(m: ChatMessage) -> MessageRead:
    """A stored message as the client reads it: files, approval cards, and the
    carrier switches and guide cards of its turn."""
    files: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    switches: list[dict[str, Any]] = []
    guides: list[dict[str, Any]] = []
    for entry in m.attachments or []:
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if kind == ACTION_CARD_KIND:
            cards.append({k: v for k, v in entry.items() if k != "kind"})
        elif kind == CARRIER_SWITCH_KIND:
            switches.append({"id": entry.get("id"), "name": entry.get("name")})
        elif kind == GUIDE_KIND:
            guides.append({k: v for k, v in entry.items() if k != "kind"})
        elif kind in (TURN_ENTRY_KIND, LEGACY_SUGGESTED_ACTIONS_KIND):
            # Bookkeeping for history, or chips stored before suggestions were
            # dropped from web chat: not for the client.
            continue
        else:
            files.append(entry)
    return MessageRead(
        id=m.id,
        conversation_id=m.conversation_id,
        role=m.role,
        content=m.content,
        tool_name=m.tool_name,
        model_spec=m.model_spec,
        input_tokens=m.input_tokens,
        output_tokens=m.output_tokens,
        created_at=m.created_at,
        attachments=_with_attachment_urls(files or None),
        action_cards=cards or None,
        carrier_switches=switches or None,
        guides=guides or None,
    )


class FilePartInput(BaseModel):
    """A file attachment in Vercel AI SDK ``FileUIPart`` format.

    Files are sent as base64 data-URLs (``data:<mediaType>;base64,…``), which is
    what the AI SDK's ``sendMessage({files})`` produces. HTTP(S) URLs are refused
    with a 422: the server never fetches a URL a caller names, and quietly
    ignoring one would run a turn that never saw its file.
    """

    mediaType: str  # noqa: N815  — camelCase to match Vercel AI SDK convention
    filename: str | None = None
    url: str = Field(pattern=r"^data:")  # a base64 data URL


class PageContext(BaseModel):
    """Which page the web chat user is currently viewing.

    Sent with every stream request so the app_ui_guide sub-agent can say "you're
    already on Settings → Team" instead of always sending a link. Only
    ``pathname`` is consumed in phase 1 (handed to
    ``PlatformDeps.current_path`` and matched against the packaged route
    catalog — never echoed back to the client). ``search`` is accepted but
    currently unused; extra keys the web client sends (``carrier_id``,
    ``screen_id``, ``referrer``, ``manifest_version``, …) are ignored rather
    than rejected, since Pydantic drops unknown fields on a plain
    ``BaseModel`` by default.
    """

    pathname: str = Field(max_length=512, pattern=r"^/[^\s?#]*$")
    search: str | None = Field(default=None, max_length=1024)


class StreamRequest(BaseModel):
    """Body for the ``/stream`` endpoint.

    Either ``message`` (non-empty text) or ``files`` (at least one attachment)
    must be provided.  Both may be present simultaneously.
    """

    message: str = Field(default="", max_length=32_000)
    model_spec: str | None = None
    """Deprecated — ignored by the server.

    All requests use the fallback chain sourced from
    ``AgentsConfig.orchestrator_models`` (``APP_AGENTS_CONFIG``).  This field
    is kept on the request body for back-compat so existing clients sending
    ``model_spec`` do not receive a validation error (see ticket 48).
    """
    files: list[FilePartInput] | None = Field(
        default=None,
        max_length=CHAT_MAX_FILES_PER_TURN,
        description="Optional file attachments (images, PDFs, text files).",
    )
    context: PageContext | None = Field(
        default=None,
        description="The page the web chat user is currently viewing.",
    )

    @model_validator(mode="after")
    def _require_content(self) -> StreamRequest:
        if not self.message.strip() and not self.files:
            raise ValueError(
                "Either message text or at least one file attachment is required"
            )
        return self


class ModelReadItem(BaseModel):
    spec: str
    display_name: str
    provider: str
    is_default: bool
    supports_vision: bool
    supports_thinking: bool
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None


class ModelsResponse(BaseModel):
    models: list[ModelReadItem]
    default: str


class ChatPreferenceRead(BaseModel):
    preferred_model: str | None


class ChatPreferenceUpdate(BaseModel):
    preferred_model: str


class GlobalConversationCreate(BaseModel):
    title: str | None = None
    user_id: int | None = None
    #: Where the conversation starts (the page the user opened it from). A hint:
    #: it must be a carrier the user belongs to (403 otherwise) and counts as
    #: confirmed. Without it the start carrier is resolved at creation.
    carrier_id: int | None = None


class GlobalConversationRead(_CarrierFields):
    id: UUID
    user_id: int
    title: str | None
    model_spec: str | None
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime | None
    last_message_at: datetime | None = None


# ── The conversation's carrier ────────────────────────────────────────────────
#
# One conversation can move between the carriers its user belongs to: the row's
# ``client_id`` is the carrier Molly is working in now and ``carrier_confirmed_at``
# when the user last named it. The URL never decides it.

#: How long a stated carrier stays confirmed (plan Q3): after this a write asks
#: the user to confirm the company again.
CARRIER_CONFIRMATION_MAX_AGE_SECONDS = 24 * 60 * 60

#: ``{carrier_id: (name, role names)}`` -- the carriers a user belongs to.
_Carriers = dict[int, tuple[str, list[str]]]


async def _user_carriers(db: AsyncSession, user_id: int) -> _Carriers:
    """The user's live carriers, by ``user_carrier_roles`` membership.

    There is no admin bypass. A soft-deleted carrier is left out: its membership
    rows outlive it, and a chat resolved to one would read and write a tenant
    somebody deleted.
    """
    rows = (
        await db.exec(  # type: ignore[call-overload]
            select(UserCarrierRole.carrier_id, Carrier.name, CarrierRole.name)
            .join(Carrier, Carrier.id == UserCarrierRole.carrier_id)
            .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
            .where(UserCarrierRole.user_id == user_id, Carrier.deleted_at.is_(None))
            .order_by(UserCarrierRole.carrier_id)
        )
    ).all()
    carriers: _Carriers = {}
    for carrier_id, carrier_name, role_name in rows:
        carriers.setdefault(carrier_id, (carrier_name or "", []))[1].append(role_name)
    return carriers


def _aware(moment: datetime | None) -> datetime | None:
    """*moment* as UTC-aware (SQLite hands back naive datetimes)."""
    if moment is not None and moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment


def _carrier_fields(conv: ChatConversation, carriers: _Carriers) -> dict[str, Any]:
    """The ``_CarrierFields`` values of *conv* for a user who belongs to *carriers*."""
    if conv.client_id not in carriers:
        return {}
    confirmed_at = _aware(conv.carrier_confirmed_at)
    fresh = confirmed_at is not None and datetime.now(UTC) - confirmed_at <= timedelta(
        seconds=CARRIER_CONFIRMATION_MAX_AGE_SECONDS
    )
    return {
        "carrier_id": conv.client_id,
        "carrier_name": carriers[conv.client_id][0] or None,
        "carrier_confirmed": fresh or len(carriers) == 1,
        "carrier_confirmed_at": confirmed_at,
    }


def _conversation_read(
    conv: ChatConversation,
    carriers: _Carriers,
    *,
    title: str | None,
    last_message_at: datetime | None = None,
) -> GlobalConversationRead:
    return GlobalConversationRead(
        id=conv.id,
        user_id=conv.user_id,
        title=title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        last_message_at=last_message_at,
        **_carrier_fields(conv, carriers),
    )


async def _last_used_carrier(
    db: AsyncSession, user_id: int, carrier_ids: set[int], *, exclude: UUID
) -> int | None:
    """The carrier of the user's most recently active other conversation.

    Only a carrier the user still belongs to counts; ``None`` when none of their
    other conversations ever had a message in one.
    """
    if not carrier_ids:
        return None
    last_at = _last_message_at()
    result = await db.exec(  # type: ignore[call-overload]
        select(ChatConversation.client_id)
        .where(
            ChatConversation.user_id == user_id,
            ChatConversation.id != exclude,
            ChatConversation.client_id.in_(carrier_ids),
            last_at.is_not(None),
        )
        .order_by(last_at.desc(), ChatConversation.created_at.desc())
        .limit(1)
    )
    return result.first()


@dataclass
class _TurnCarrier:
    """Where a turn starts: the carrier, since when it is confirmed, who is reachable."""

    client_id: int | None
    name: str | None
    selected_at: datetime | None
    carriers: _Carriers


async def _resolve_turn_carrier(
    db: AsyncSession, user_id: int, conv: ChatConversation
) -> _TurnCarrier:
    """The carrier a turn starts in, in order:

    1. the conversation's own, restored with its confirmation, while the user
       still belongs to it (a page-carrier hint was stamped confirmed when the
       conversation was created);
    2. the user's only carrier (confirmed);
    3. the carrier of their most recently active conversation (NOT confirmed:
       reads go ahead, the first write asks once, naming the company);
    4. none -- Molly asks which company when a request needs one.

    A user with exactly one carrier is always confirmed.
    """
    carriers = await _user_carriers(db, user_id)
    client_id = conv.client_id if conv.client_id in carriers else None
    selected_at = _aware(conv.carrier_confirmed_at) if client_id is not None else None
    if client_id is None:
        if len(carriers) == 1:
            client_id = next(iter(carriers))
        else:
            client_id = await _last_used_carrier(
                db, user_id, set(carriers), exclude=conv.id
            )
    if client_id is not None and len(carriers) == 1:
        selected_at = datetime.now(UTC)
    name = (carriers[client_id][0] or None) if client_id is not None else None
    return _TurnCarrier(client_id, name, selected_at, carriers)


# ── Conversation history ──────────────────────────────────────────────────────
#
# Every chat entry that does not name a conversation starts a new one (fm-web
# ``ChatPage``), so the list is the only way back to an earlier thread. It
# therefore leaves out the conversations nobody wrote in — one is created on
# every visit and they pushed real threads out of the page — sorts by the
# newest message rather than by creation, and titles each from its first
# question. All three are derived when read, so every existing conversation
# gets them without a backfill.

_TITLE_CHARS = 80
# How much of the first message the title is cut from. A message can hold a
# pasted document, and only its opening is ever shown; the margin covers the
# whitespace the title collapses.
_TITLE_SOURCE_CHARS = 400


def _last_message_at() -> Any:
    return (
        select(func.max(ChatMessage.created_at))
        .where(ChatMessage.conversation_id == ChatConversation.id)
        .correlate(ChatConversation)
        .scalar_subquery()
    )


def _first_user_message() -> Any:
    return (
        select(func.substr(ChatMessage.content, 1, _TITLE_SOURCE_CHARS))
        .where(
            ChatMessage.conversation_id == ChatConversation.id,
            ChatMessage.role == "user",
        )
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        .limit(1)
        .correlate(ChatConversation)
        .scalar_subquery()
    )


def _display_title(conv: ChatConversation, first_message: str | None) -> str | None:
    if conv.title:
        return conv.title
    text = " ".join((first_message or "").split())
    if not text:
        return None
    if len(text) <= _TITLE_CHARS:
        return text
    return text[: _TITLE_CHARS - 1].rstrip() + "…"


async def _conversation_rows(
    db: AsyncSession,
    *where: Any,
    only_with_messages: bool,
    limit: int | None = None,
    offset: int = 0,
) -> list[tuple[ChatConversation, datetime | None, str | None]]:
    """``(conversation, last_message_at, display title)``, newest activity first."""
    last_at = _last_message_at()
    stmt = select(
        ChatConversation,
        last_at.label("last_message_at"),
        _first_user_message().label("first_message"),
    ).where(*where)
    if only_with_messages:
        stmt = stmt.where(last_at.is_not(None))
    stmt = stmt.order_by(last_at.desc(), ChatConversation.created_at.desc())
    if limit is not None:
        stmt = stmt.limit(limit).offset(offset)
    rows = (await db.exec(stmt)).all()
    return [
        (conv, last_message_at, _display_title(conv, first_message))
        for conv, last_message_at, first_message in rows
    ]


async def _page_of_messages(
    db: AsyncSession,
    conversation_id: UUID,
    *,
    limit: int,
    offset: int,
    tail: bool,
) -> list[ChatMessage]:
    """Messages oldest first; ``tail`` takes the page from the newest end."""
    stmt = select(ChatMessage).where(ChatMessage.conversation_id == conversation_id)
    if not tail:
        stmt = (
            stmt.order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .limit(limit)
            .offset(offset)
        )
        return list((await db.exec(stmt)).all())
    stmt = (
        stmt.order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(reversed((await db.exec(stmt)).all()))


_TAIL_DESCRIPTION = (
    "Return the newest `limit` messages (still oldest first) instead of the "
    "oldest, so a long conversation opens on its latest turns. With it, "
    "`offset` counts back from the newest message."
)


# ── Conversation endpoints (carrier-scoped aliases) ──────────────────────────
#
# Kept for one release for clients still on ``/carriers/{client_id}/chat/...``.
# ``ClientDep`` checks the user belongs to the path carrier; the conversation
# itself is found by id and owner only -- its carrier is state that may have
# moved since the client last looked (``use_carrier``).


@conversation_router.post("", response_model=ConversationRead, status_code=201)
async def create_conversation(
    body: ConversationCreate,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> Any:
    """Create a new conversation thread starting in the path carrier (confirmed)."""
    assert client.id is not None  # always populated for fetched rows
    assert current_user.id is not None
    carriers = await _user_carriers(db, current_user.id)
    conv = await _create_conversation(
        db,
        user_id=current_user.id,
        title=body.title,
        carrier_id=client.id,
        carriers=carriers,
    )
    return _conversation_read(conv, carriers, title=conv.title)


@conversation_router.get("", response_model=list[ConversationRead])
async def list_conversations(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List the current user's non-archived conversations now working in this client.

    Only conversations with at least one message, newest activity first. The
    canonical ``GET /api/v1/chat/conversations`` lists every carrier.
    """
    rows = await _conversation_rows(
        db,
        ChatConversation.client_id == client.id,
        ChatConversation.user_id == current_user.id,
        ChatConversation.archived_at.is_(None),
        only_with_messages=True,
        limit=limit,
        offset=offset,
    )
    carriers = await _user_carriers(db, current_user.id)
    return [
        _conversation_read(c, carriers, title=title, last_message_at=last_at)
        for c, last_at, title in rows
    ]


@conversation_router.get("/{conversation_id}", response_model=ConversationRead)
async def get_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> Any:
    """Fetch a single conversation by ID."""
    return await _read_conversation(db, conversation_id, current_user.id)


@conversation_router.patch("/{conversation_id}", response_model=ConversationRead)
async def rename_conversation(
    conversation_id: UUID,
    body: ConversationRename,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> Any:
    """Rename a conversation (title 1-120 chars; 404 if not yours or archived)."""
    return await _rename(db, conversation_id, current_user.id, body.title)


@conversation_router.get(
    "/{conversation_id}/messages", response_model=list[MessageRead]
)
async def list_messages(
    conversation_id: UUID,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    tail: bool = Query(default=False, description=_TAIL_DESCRIPTION),
) -> Any:
    """List messages in a conversation, oldest first."""
    await _get_conversation_or_404(db, conversation_id, current_user.id)
    msgs = await _page_of_messages(
        db, conversation_id, limit=limit, offset=offset, tail=tail
    )
    return [_message_read(m) for m in msgs]


@conversation_router.post("/{conversation_id}/stream")
async def stream_conversation(
    conversation_id: UUID,
    body: StreamRequest,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> StreamingResponse:
    """SSE streaming endpoint (Vercel AI SDK format).

    Returns ``text/event-stream`` using the Vercel AI SSE protocol so the
    frontend can consume the stream with ``@ai-sdk/react``'s ``useChat`` hook.
    Anti-buffering response headers come from the stream (``stream.headers``).

    429 when the carrier's monthly Molly credit is spent, 409 while the
    conversation's previous turn is still streaming.
    """
    # Only the streaming endpoint actually calls into fleetmule_agents.
    _require_agents_configured()

    conv = await _get_conversation_or_404(db, conversation_id, current_user.id)

    return await _stream_turn(db=db, user=current_user, conv=conv, body=body)


@conversation_router.post("/{conversation_id}/stop", status_code=204)
async def stop_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> None:
    """Stop the conversation's running turn. 204 whether or not one is running."""
    await _get_conversation_or_404(db, conversation_id, current_user.id)
    await _request_stop(conversation_id)


@conversation_router.delete("/{conversation_id}", status_code=204)
async def archive_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> None:
    """Soft-archive a conversation (sets archived_at)."""
    await _archive(db, conversation_id, current_user.id)


# ── Models endpoint ───────────────────────────────────────────────────────────


@global_chat_router.get(
    "/models", response_model=ModelsResponse, include_in_schema=False
)
async def list_models(current_user: CurrentUser) -> Any:
    """Return allowed models with display metadata.

    Intersects APP_CHAT_ALLOWED_MODELS with the static registry.
    Marks the entry matching APP_CHAT_DEFAULT_MODEL as is_default=True.
    """
    settings = _settings_module.get_settings()
    items = []
    for spec in settings.CHAT_ALLOWED_MODELS:
        info = get_model_info(spec)
        items.append(
            ModelReadItem(
                spec=info.spec,
                display_name=info.display_name,
                provider=info.provider,
                is_default=(spec == settings.CHAT_DEFAULT_MODEL),
                supports_vision=info.supports_vision,
                supports_thinking=info.supports_thinking,
                input_price_per_mtok=info.input_price_per_mtok,
                output_price_per_mtok=info.output_price_per_mtok,
            )
        )
    return ModelsResponse(models=items, default=settings.CHAT_DEFAULT_MODEL)


# ── Conversation endpoints (canonical, user-scoped) ──────────────────────────
#
# A conversation belongs to its user and works in one of the user's carriers at a
# time (``client_id``, moved by ``use_carrier``); no carrier id is needed in the
# path. Creating one may hint the carrier the user opened it from.
#
# Specifying a ``user_id`` that differs from the requesting user returns 403 for
# non-admins -- creating conversations on behalf of another user is not permitted.


async def _start_carrier(
    db: AsyncSession,
    *,
    user_id: int,
    carriers: _Carriers,
    hint: int | None,
    exclude: UUID,
) -> tuple[int | None, datetime | None]:
    """``(carrier id, confirmed_at)`` a new conversation starts in.

    The hint and the user's only carrier are confirmed; a carrier merely used
    last is stored unconfirmed (the first write asks once). The same order as
    ``_resolve_turn_carrier`` so the row and the turn agree.
    """
    now = datetime.now(UTC)
    if hint is not None:
        return hint, now
    if len(carriers) == 1:
        return next(iter(carriers)), now
    return await _last_used_carrier(db, user_id, set(carriers), exclude=exclude), None


async def _reusable_empty_conversation(
    db: AsyncSession, user_id: int
) -> ChatConversation | None:
    """The user's newest non-archived conversation that has no messages.

    One whose turn is running here is never reused (its user row may not be
    stored yet).
    """
    result = await db.exec(  # type: ignore[call-overload]
        select(ChatConversation)
        .where(
            ChatConversation.user_id == user_id,
            ChatConversation.archived_at.is_(None),
            _last_message_at().is_(None),
        )
        .order_by(ChatConversation.created_at.desc())
        .limit(5)
    )
    for conv in result.all():
        stream = _live_streams.get(conv.id)
        if stream is None or stream.finished.done():
            return conv
    return None


async def _create_conversation(
    db: AsyncSession,
    *,
    user_id: int,
    title: str | None,
    carrier_id: int | None,
    carriers: _Carriers,
) -> ChatConversation:
    """Insert a conversation (or reuse the user's empty one) with its start carrier.

    *carrier_id* is the hint (the caller has checked the owner belongs to it);
    without one the start carrier is resolved by ``_start_carrier``.
    """
    reused = await _reusable_empty_conversation(db, user_id)
    client_id, confirmed_at = await _start_carrier(
        db,
        user_id=user_id,
        carriers=carriers,
        hint=carrier_id,
        exclude=reused.id if reused is not None else uuid.uuid4(),
    )
    if reused is not None:
        conv = reused
        conv.client_id = client_id
        conv.carrier_confirmed_at = confirmed_at
        if title is not None:
            conv.title = title
        conv.updated_at = datetime.now(UTC)
        await conv.save(db)
        logger.info(
            "chat_conversation_reused",
            conversation_id=str(conv.id),
            user_id=user_id,
            carrier_id=client_id,
        )
        return conv
    conv = ChatConversation(
        client_id=client_id,
        carrier_confirmed_at=confirmed_at,
        user_id=user_id,
        title=title,
    )
    await conv.save(db)
    logger.info(
        "chat_conversation_created",
        conversation_id=str(conv.id),
        user_id=user_id,
        carrier_id=client_id,
    )
    return conv


async def _read_conversation(
    db: AsyncSession, conversation_id: UUID, user_id: int | None
) -> GlobalConversationRead:
    """One conversation as the client reads it (ownership checked)."""
    conv = await _get_conversation_or_404(db, conversation_id, user_id)
    rows = await _conversation_rows(
        db, ChatConversation.id == conv.id, only_with_messages=False
    )
    # Empty only if it was deleted between the two reads: answer from the row
    # already held rather than raising.
    _, last_at, title = rows[0] if rows else (conv, None, conv.title)
    carriers = await _user_carriers(db, conv.user_id)
    return _conversation_read(conv, carriers, title=title, last_message_at=last_at)


async def _rename(
    db: AsyncSession, conversation_id: UUID, user_id: int | None, title: str
) -> GlobalConversationRead:
    """Set a user-chosen title on the caller's own live conversation.

    404 (never 403) when it is not theirs, is archived, or sits in a carrier they
    no longer belong to. The ``last_message_at`` ordering is untouched: it is
    read from the messages, not the conversation row.
    """
    conv = await _get_conversation_or_404(db, conversation_id, user_id)
    if conv.archived_at is not None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    conv.title = title
    await conv.save(db)
    logger.info("chat_conversation_renamed", conversation_id=str(conversation_id))
    return await _read_conversation(db, conversation_id, user_id)


async def _archive(
    db: AsyncSession, conversation_id: UUID, user_id: int | None
) -> None:
    conv = await _get_conversation_or_404(db, conversation_id, user_id)
    conv.archived_at = datetime.now(UTC)
    await conv.save(db)
    # The model history holds tool results (driver PII the transcript never
    # showed): it does not outlive the conversation's visible life.
    await ChatService().clear_history(db, conversation_id)
    logger.info("chat_conversation_archived", conversation_id=str(conversation_id))


@global_conversation_router.post(
    "/conversations", response_model=GlobalConversationRead, status_code=201
)
async def create_global_conversation(
    body: GlobalConversationCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Create a new conversation for the current user.

    ``carrier_id`` (optional) is the carrier the user opened it from: it must be
    one they belong to (403 otherwise), and the conversation starts there,
    confirmed. Without it the start carrier is resolved here: the user's only
    carrier (confirmed), else the carrier of their latest conversation (stored
    unconfirmed). The user's newest empty conversation is reused rather than
    adding another.
    """
    assert current_user.id is not None
    is_admin = current_user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    if body.user_id is not None and body.user_id != current_user.id and not is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot create conversations on behalf of other users",
        )
    target_user_id = body.user_id if body.user_id is not None else current_user.id
    # Membership of the hint is the *owner's*: a carrier the target user does not
    # belong to would start their conversation in a tenant they cannot reach.
    carriers = await _user_carriers(db, target_user_id)
    if body.carrier_id is not None and body.carrier_id not in carriers:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this carrier",
        )
    conv = await _create_conversation(
        db,
        user_id=target_user_id,
        title=body.title,
        carrier_id=body.carrier_id,
        carriers=carriers,
    )
    return _conversation_read(conv, carriers, title=conv.title)


@global_conversation_router.get(
    "/conversations", response_model=list[GlobalConversationRead]
)
async def list_global_conversations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    include_archived: bool = Query(default=False),
    carrier_id: int | None = Query(
        default=None, description="Only conversations now working in this carrier."
    ),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List the current user's conversations across all their carriers.

    Each row carries ``carrier_id`` / ``carrier_name`` (the carrier it is working
    in now). Only conversations with at least one message, newest activity
    first. Archived ones are excluded unless ``include_archived=true``. A
    conversation in a carrier the user no longer belongs to is not listed.
    """
    carriers = await _user_carriers(db, current_user.id)
    where = [
        ChatConversation.user_id == current_user.id,
        or_(
            ChatConversation.client_id.is_(None),
            ChatConversation.client_id.in_(set(carriers)),
        ),
    ]
    if carrier_id is not None:
        where.append(ChatConversation.client_id == carrier_id)
    if not include_archived:
        where.append(ChatConversation.archived_at.is_(None))
    rows = await _conversation_rows(
        db, *where, only_with_messages=True, limit=limit, offset=offset
    )
    return [
        _conversation_read(c, carriers, title=title, last_message_at=last_at)
        for c, last_at, title in rows
    ]


@global_conversation_router.get(
    "/conversations/{conversation_id}", response_model=GlobalConversationRead
)
async def get_global_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Fetch a single conversation by ID, with its current carrier."""
    return await _read_conversation(db, conversation_id, current_user.id)


@global_conversation_router.patch(
    "/conversations/{conversation_id}", response_model=GlobalConversationRead
)
async def rename_global_conversation(
    conversation_id: UUID,
    body: ConversationRename,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Rename a conversation (title 1-120 chars; 404 if not yours or archived)."""
    return await _rename(db, conversation_id, current_user.id, body.title)


@global_conversation_router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageRead],
)
async def list_global_messages(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    tail: bool = Query(default=False, description=_TAIL_DESCRIPTION),
) -> Any:
    """List messages in a conversation, oldest first."""
    await _get_conversation_or_404(db, conversation_id, current_user.id)
    msgs = await _page_of_messages(
        db, conversation_id, limit=limit, offset=offset, tail=tail
    )
    return [_message_read(m) for m in msgs]


@global_conversation_router.post("/conversations/{conversation_id}/stream")
async def stream_global_conversation(
    conversation_id: UUID,
    body: StreamRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> StreamingResponse:
    """SSE streaming endpoint (Vercel AI SDK format) -- the canonical one.

    The turn starts in the conversation's carrier (or the start-carrier rules
    pick one) and Molly may switch it mid-turn; the carrier the turn ends in is
    saved on the conversation. 429 when the start carrier's monthly credit is
    spent, 409 while the previous turn is still streaming.
    """
    _require_agents_configured()

    conv = await _get_conversation_or_404(db, conversation_id, current_user.id)

    return await _stream_turn(db=db, user=current_user, conv=conv, body=body)


@global_conversation_router.post(
    "/conversations/{conversation_id}/stop", status_code=204
)
async def stop_global_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Stop a conversation's running turn. 204 even if none is running."""
    await _get_conversation_or_404(db, conversation_id, current_user.id)
    await _request_stop(conversation_id)


@global_conversation_router.delete("/conversations/{conversation_id}", status_code=204)
async def archive_global_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Soft-archive a conversation (sets archived_at)."""
    await _archive(db, conversation_id, current_user.id)


# ── User preferences endpoints ────────────────────────────────────────────────


@preferences_router.get(
    "/chat-preferences", response_model=ChatPreferenceRead, include_in_schema=False
)
async def get_chat_preferences(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Return the current user's chat preferences.

    Auto-creates the row on first access (upsert-on-read pattern).
    """
    pref = await _get_or_create_preference(db, current_user.id)
    return ChatPreferenceRead(preferred_model=pref.preferred_model)


@preferences_router.patch(
    "/chat-preferences", response_model=ChatPreferenceRead, include_in_schema=False
)
async def update_chat_preferences(
    body: ChatPreferenceUpdate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Update the current user's preferred model.

    Returns 400 if the model is not in APP_CHAT_ALLOWED_MODELS.
    """
    settings = _settings_module.get_settings()
    if body.preferred_model not in settings.CHAT_ALLOWED_MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model not allowed",
        )
    pref = await _get_or_create_preference(db, current_user.id)
    pref.preferred_model = body.preferred_model
    await pref.save(db)
    return ChatPreferenceRead(preferred_model=pref.preferred_model)


# ── Streaming a turn ──────────────────────────────────────────────────────────


async def _credit_ok(deps: Any) -> bool:
    """The monthly Molly credit check, asked about ``deps.client_id`` at the time.

    ``Molly.open_native`` runs it once for the carrier the turn starts in, before a
    stream (``ChatRequest.credit_checked`` is then set); the agents' ``use_carrier``
    asks the same hook, with the deps pointing at the target, before a switch. A
    turn with no carrier is not checked.
    """
    if deps.client_id is None:
        return True
    from fleetmule_core.db.session import AsyncSessionPool  # noqa: PLC0415
    from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
        CATEGORY_MOLLY_AGENT,
    )
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        check_credit_limit,
    )

    # A session of its own: ``open_native`` bounds this check with a timeout, and
    # a cancel in the middle of a query must not leave the request's session
    # (which stores the user's row next) unusable.
    async with AsyncSessionPool() as credit_db:
        allowed, _used, _limit = await check_credit_limit(
            credit_db, deps.client_id, CATEGORY_MOLLY_AGENT
        )
    return allowed


async def _build_deps(
    db: AsyncSession,
    user: Any,
    turn_carrier: _TurnCarrier,
    conversation_id: UUID,
    page_context: PageContext | None,
    offers: list[ChatFileOffer | None],
) -> Any:
    """The turn's ``PlatformDeps``: who is asking, which carriers they can reach,
    which one the conversation is working in and whether the user confirmed it."""
    from fleetmule_agents import CarrierSummary, PlatformDeps  # noqa: PLC0415

    from src.services.chat.web_surface import (  # noqa: PLC0415
        FILE_OFFERS_KEY,
        attach_unavailable_connectors,
    )

    settings = _settings_module.get_settings()
    metadata: dict[str, Any] = {
        "surface": "web",
        "conversation_id": str(conversation_id),
        FILE_OFFERS_KEY: {o.reference: o for o in offers if o is not None},
    }
    # Tell Molly this is not the conversation's first turn, so a company the
    # user already confirmed stays confirmed even if the stored history comes
    # back empty. An earlier assistant row is the proof of an earlier turn.
    from sqlalchemy import exists, select  # noqa: PLC0415

    has_turns = await db.scalar(
        select(
            exists().where(
                ChatMessage.conversation_id == conversation_id,
                ChatMessage.role == "assistant",
            )
        )
    )
    if has_turns:
        metadata["conversation_has_turns"] = True
    deps = PlatformDeps(
        external_user_id=str(user.id),
        api_base_url=f"http://localhost:{settings.API_PORT or 8000}",
        frontend_base_url=settings.FRONTEND_BASE_URL,
        # The Tier-2 REST tools refuse to run without the bot key.
        bot_api_key=settings.BOT_API_KEY.get_secret_value(),
        client_id=turn_carrier.client_id,
        # The carrier's name for Molly's prompt. Without it the orchestrator
        # sees only "client_id=13" and calls the company "carrier 13".
        active_carrier_name=turn_carrier.name,
        # The reachable set: always every carrier the user belongs to, so Molly
        # can ``use_carrier`` between them (offered when there are two or more).
        available_carriers=[
            CarrierSummary(id=cid, name=name, role_names=sorted(roles))
            for cid, (name, roles) in turn_carrier.carriers.items()
        ],
        carrier_selected_at=turn_carrier.selected_at,
        carrier_confirmation_max_age_seconds=CARRIER_CONFIRMATION_MAX_AGE_SECONDS,
        metadata=metadata,
        db=db,
        user=user,
        system_role=getattr(user, "role", None),
        # Only the pathname (never ``search``), matched against the packaged
        # route catalog and never echoed back to the client.
        current_path=page_context.pathname if page_context is not None else None,
    )
    # Connectors this deployment has not set up (computed from Settings, not
    # os.environ). No-op on an agents pin without the field.
    attach_unavailable_connectors(deps)
    return deps


async def _stream_turn(
    *,
    db: AsyncSession,
    user: Any,
    conv: ChatConversation,
    body: StreamRequest,
) -> StreamingResponse:
    """Open a Molly web stream for ``/stream`` and wrap it in the SSE response.

    The turn starts in the conversation's carrier (``_resolve_turn_carrier``).
    Order: the per-conversation claim (409); then ``open_web_stream``, whose
    credit check of that carrier answers 429 before any response or row exists.
    A rejected turn leaves no message behind. The user's message is stored by
    the stream's ``before_turn`` (first step; a failure ends the turn). The stream
    is Molly's (queue, ack, keepalive, disconnect, Stop, screening, encoding);
    the hooks of ``TurnRecorder`` store the rows.
    """
    from fleetmule_agents import (  # noqa: PLC0415
        ChatRequest,
        FileInput,
        TurnFailedError,
    )

    from src.services.chat.molly import get_molly  # noqa: PLC0415
    from src.services.chat.turn_recorder import TurnRecorder  # noqa: PLC0415
    from src.services.chat.turn_session import TurnDb  # noqa: PLC0415
    from src.services.chat.web_surface import EXPORT_CARDS_KEY  # noqa: PLC0415

    assert user.id is not None
    conversation_id = conv.id
    turn_carrier = await _resolve_turn_carrier(db, user.id, conv)
    # Nothing below reads the request's session: the turn has its own. FastAPI
    # releases ``get_db`` only after the response is sent, i.e. after the whole
    # stream, so close it here rather than hold a pooled connection idle for the
    # turn. The loaded ``user`` and ``conv`` stay readable (no expire on close).
    await db.close()
    offers = build_chat_file_offers(
        body.files or [],
        client_id=turn_carrier.client_id,
        conversation_id=conversation_id,
    )
    for part, offer in zip(body.files or [], offers, strict=True):
        if offer is None:
            logger.info(
                "chat_attachment_not_offered",
                conversation_id=str(conversation_id),
                media_type=part.mediaType,
            )
    # The turn's own session (SR-17): in-process tool writes go through
    # ``deps.db`` and must be committed when the turn ends, and the request's
    # session is never committed and may be closed while the stream runs. It is
    # settled by the hooks below and closed on every path out of this function.
    turn_db = TurnDb(conversation_id)
    try:
        # The user row must belong to the turn's session too: a tool that
        # relates a new row to ``deps.user`` would otherwise pull an object of
        # the request's session into this one.
        turn_user = await turn_db.session.get(type(user), user.id) or user
        deps = await _build_deps(
            turn_db.session,
            turn_user,
            turn_carrier,
            conversation_id,
            body.context,
            offers,
        )
        # Setup reads are done: hand the connection back until a tool needs it.
        await turn_db.release_connection()
        # This turn's user row id exists before the turn does: the history key
        # names it, so the turn's snapshot is saved on this row however late it
        # is booked.
        user_message_id = uuid.uuid4()
        request = ChatRequest(
            text=body.message,
            conversation_key=history_key(conversation_id, user_message_id),
            deps=deps,
            files=[
                FileInput(
                    filename=o.filename, mime=o.mime, data=o.content, ref=o.reference
                )
                for o in offers
                if o is not None
            ],
            credit_check=_credit_ok,
            # Pass the user id unconditionally: an id with no model override
            # shares the common orchestrator.
            model_user_id=user.id,
            usage_metadata={"conversation_id": str(conversation_id)},
            # A web turn is bounded like any other: the facade's turn deadline,
            # wrap-up and ``Failed`` path end it instead of an unbounded run.
            budget_seconds=_settings_module.get_settings().CHAT_TURN_BUDGET_SECONDS,
        )
        recorder = TurnRecorder(
            ChatService(),
            conversation_id,
            extra_file_cards=lambda: deps.metadata.get(EXPORT_CARDS_KEY, []),
        )
        user_attachments = (
            [
                {"filename": f.filename or "", "mediaType": f.mediaType}
                for f in body.files
            ]
            if body.files
            else None
        )

        async def before_turn() -> None:
            # The user's row first, on a session of its own. A failure here
            # fails the turn (the stream sends the error chunk and the model
            # never runs), so the assistant row can never precede the message it
            # answers. Then the offers, best-effort (it catches its own errors).
            await recorder.store_user_message(
                body.message, message_id=user_message_id, attachments=user_attachments
            )
            await persist_chat_file_offers(
                offers,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
            )

        async def on_done(result: Any) -> None:
            # Commit first: the writes the reply may describe are durable
            # whatever the row writes below do.
            await turn_db.settle()
            await recorder.on_done(result)

        async def on_failed(failure: Any) -> None:
            # A failed or stopped turn commits too: a tool that told the person
            # "saved" must not roll back silently.
            await turn_db.settle()
            await recorder.on_failed(failure)

        run_claim = await _claim_conversation_run(conversation_id)
        try:
            stream = await get_molly().open_web_stream(
                request,
                on_done=on_done,
                on_failed=on_failed,
                before_turn=before_turn,
                keepalive_seconds=_KEEPALIVE_INTERVAL_SECONDS,
                log_context={"conversation_id": str(conversation_id)},
            )
        except TurnFailedError as exc:
            run_claim.release()
            if exc.failed.tag == "credit_limit":
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Monthly AI chat credit limit reached. Please contact your administrator.",
                ) from None
            raise
        except BaseException:
            run_claim.release()
            raise
    except BaseException:
        # No stream, so nothing else will close the turn's session.
        await turn_db.aclose()
        raise

    # The claim lives exactly as long as the turn, not the HTTP response: a
    # browser disconnect does not end the turn.
    _live_streams[conversation_id] = stream
    watcher = _start_stop_watcher(conversation_id, stream)

    def _turn_over(_: object) -> None:
        watcher.cancel()
        if _live_streams.get(conversation_id) is stream:
            del _live_streams[conversation_id]
        run_claim.release()
        # Backstop: the hooks settle and close the session, but a turn that ends
        # without either (process shutdown, a cancel that was not a Stop) must
        # not leave it open.
        turn_db.close_soon()

    stream.add_done_callback(_turn_over)
    return StreamingResponse(
        stream, media_type="text/event-stream", headers=stream.headers
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _get_conversation_or_404(
    db: AsyncSession,
    conversation_id: UUID,
    user_id: int | None,
) -> ChatConversation:
    """Fetch a conversation owned by *user_id* or raise 404.

    Ownership is the whole check. The conversation's carrier is mutable state
    (``use_carrier`` moves it), so it is neither compared with a path carrier nor
    required to be one: the carrier routes' ``ClientDep`` already checked the user
    belongs to the path carrier, and a turn re-checks membership of the carrier it
    starts in. A ``None`` *user_id* is treated as "no match" rather than "no filter".
    """
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    conv = await ChatConversation.find(db, conversation_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    # A user taken off the conversation's carrier no longer reaches its chats:
    # the transcript and model history carry that carrier's data.
    if conv.client_id is not None and conv.client_id not in await _user_carriers(
        db, user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conv


async def _get_or_create_preference(
    db: AsyncSession,
    user_id: int | None,
) -> UserChatPreference:
    """Return or auto-create the user's chat preference row.

    Race-safe: two concurrent first-access requests for the same user_id
    will both attempt the INSERT; the second one catches IntegrityError,
    rolls back, and re-fetches the now-committed row.
    """
    if user_id is None:
        # Defensive: callers always pass an authenticated user.id, but the
        # type system models it as Optional[int].
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    pref = await UserChatPreference.find(db, user_id)
    if pref is None:
        try:
            pref = UserChatPreference(user_id=user_id)
            await pref.save(db)
        except IntegrityError:
            await db.rollback()
            pref = await UserChatPreference.find(db, user_id)
            if pref is None:
                # Should never happen — the IntegrityError implies a row
                # was concurrently committed.
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to load chat preferences",
                ) from None
    return pref
