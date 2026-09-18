"""Chat endpoints for the web AI assistant.

Routes:
  POST   /api/v1/carriers/{client_id}/chat/conversations
  GET    /api/v1/carriers/{client_id}/chat/conversations
  GET    /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}
  GET    /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}/messages
  POST   /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}/stream
  DELETE /api/v1/carriers/{client_id}/chat/conversations/{conversation_id}

  GET    /api/v1/chat/models           (global — no client_id needed)
  GET    /api/v1/users/me/chat-preferences
  PATCH  /api/v1/users/me/chat-preferences

Routes are always registered but feature-gated at request time via the
``require_chat_enabled`` dependency.  When APP_CHAT_ENABLED=False the
dependency raises HTTP 404 so the feature is invisible to clients.
Registering unconditionally is necessary so that the routes exist in the test
application instance (which is created at import time before test fixtures
can override settings).

Streaming uses ``pydantic_ai.ui.vercel_ai.VercelAIAdapter`` which produces
Vercel AI SDK–compatible SSE frames.  The orchestrator Agent is a
process-global singleton (built once in ``ChatService``) — it is stateless
between runs and can serve N concurrent requests.  Per-request state
(db, user, client_id) is injected via ``run(deps=platform_deps)`` at
call time.  The producer/consumer queue pattern is retained so that
the streaming generator remains isolated inside its own asyncio.Task.

Concurrency across requests is N conversations, not N runs per conversation:
a ``/stream`` on a conversation whose previous turn is still running is
answered 409 (see ``_ConversationRunRegistry``).  A conversation is only ever
addressed by the id in the path — there is no id-less stream route and no
"most recent conversation" fallback on the server; that selection is the
client's, and ``POST .../conversations`` always inserts a fresh row.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypedDict, assert_never
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_chat_preference import UserChatPreference
from fleetmule_core.services.chat.chat_service import ChatService
from fleetmule_core.services.chat.models_registry import get_model_info
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

import src.settings as _settings_module
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.services.chat.attachments import (
    ChatFileOffer,
    build_attached_file_resolver,
    note_block,
    offer_chat_files,
)
from src.utils.extractors import (
    ExtractBudget,
    Extracted,
    ExtractOutcome,
    Rejected,
    Summarized,
    extract_for_chat,
    is_extractable,
)
from src.utils.filenames import is_inline_unsafe

if TYPE_CHECKING:
    # Runtime-only pydantic-ai types used solely as type annotations. Kept
    # under TYPE_CHECKING so the module import cost stays low and the
    # ``from __future__ import annotations`` stringification handles the
    # forward reference.
    from fleetmule_core.services.chat.chat_service import PreparedRun
    from pydantic_ai.ui.vercel_ai.request_types import SubmitMessage

logger = structlog.get_logger(__name__)

# ── SSE streaming tuning knobs ────────────────────────────────────────────────
# pydantic_ai.ui.vercel_ai.VercelAIAdapter emits the Vercel AI SDK v5
# UIMessageStream protocol on the wire: proper SSE with JSON payloads shaped
# ``data: {"type":"text-delta",...}\n\n``. Every custom frame we push through
# the same StreamingResponse must be SSE-compatible; otherwise the client's
# EventSourceParserStream misinterprets our chunks and Zod-validates the
# adapter's real chunks against the wrong parsed line boundary.
#
# SSE comments (``: text\n\n``) are universally ignored by SSE parsers per
# the HTML Living Standard's event-stream algorithm — perfect vehicle for
# instant-ack and keepalive because they touch the wire without producing
# a parseable event on the client.
_INSTANT_ACK_FRAME = ": ack\n\n"
_HEARTBEAT_FRAME = ": keepalive\n\n"

# Client-facing ``errorText`` for the v5 ``error`` chunk. Never the exception's
# own text: a pydantic-ai ``UserError`` or a provider ``ModelHTTPError`` reads
# as gibberish in a toast at best and echoes a response body at worst.
_USAGE_LIMIT_ERROR_TEXT = (
    "Usage limit reached for this session. Please start a new conversation."
)
_GENERIC_ERROR_TEXT = "An unexpected error occurred. Please try again."

# Idle timeout after which the consumer emits a keepalive. Chosen to sit well
# below common ALB/CloudFront idle-timeout defaults (60s) without adding
# meaningful traffic.
_KEEPALIVE_INTERVAL_SECONDS = 10.0

# Producer→consumer queue cap. Applies backpressure on the model stream if the
# consumer stalls (e.g. slow client) so memory doesn't balloon on long runs.
_STREAM_QUEUE_MAX = 100

# Max chars per narration frame. Sub-agent text deltas can arrive as long
# sentences; UI chip only needs a snippet. Longer buffers get truncated
# with an ellipsis so we don't ship kilobytes over SSE for a status hint.
_NARRATION_MAX_CHARS = 400

# Hard upper bound on decoded attachment size in bytes. Protects the request
# path from memory blow-ups on huge uploads independently of any per-format
# extractor cap.
_EXTRACT_HARD_BYTES_CAP = 10 * 1024 * 1024

# Max files processed in parallel per request. ``StreamRequest.files``
# caps input at 10, so worst-case fan-out without this bound would be:
# 10 asyncio threadpool workers held by xlsx/csv parsers, 10 concurrent
# summarizer LLM calls (provider rate limits + cost spike), and — most
# importantly — 10 concurrent writes on the request's AsyncSession, which
# SQLAlchemy explicitly disallows.
_EXTRACT_CONCURRENCY = 3


class _StreamMetrics(TypedDict):
    """Timing counters shared between the producer and consumer.

    Written by both nested coroutines and read once by the terminal
    ``chat_stream_completed`` log line, so the fields need to be a plain
    mutable mapping — a ``TypedDict`` keeps the assignment sites checkable
    without pulling in a full dataclass.
    """

    first_frame_ms: int | None
    first_model_frame_ms: int | None
    heartbeat_count: int
    disconnected: bool


# ── Per-conversation run guard ────────────────────────────────────────────────
#
# One conversation, one live run. ``prepare_run()`` loads the history and
# persists the user message *before* the model is called, so two overlapping
# streams on one conversation each build a history that lacks the other's
# turn and then persist assistant rows that interleave in ``chat_messages``.
# QA sweep gs-e2e-6 hit exactly this: two browser sessions of one user landed
# on the same conversation and the second ``/stream`` was accepted seven
# seconds into the first. The second caller now gets 409 instead of a silent
# merge. Queueing was rejected: it would pin an HTTP connection for the whole
# of a turn the caller cannot see, while the web client already serialises
# turns per tab and can render a 409.
#
# In-process on purpose. The run itself is in-process — a producer task tied
# to the request, cancelled with it, one worker per container — so the claim
# lives exactly as long as that task and needs no TTL. Several API tasks
# behind a load balancer would need the same claim in Redis (``SET NX EX``);
# this registry is the single place to swap.

_STREAM_CONFLICT_DETAIL = (
    "A response is already streaming in this conversation. "
    "Wait for it to finish before sending another message."
)


class _RunClaim:
    """Ownership of one conversation's live run. ``release`` is idempotent."""

    __slots__ = ("_registry", "_released", "conversation_id")

    def __init__(
        self, conversation_id: UUID, registry: _ConversationRunRegistry
    ) -> None:
        self.conversation_id = conversation_id
        self._registry = registry
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._registry._drop(self)


class _ConversationRunRegistry:
    """Which conversations have a run in flight in this process.

    Single-threaded asyncio: ``claim`` has no await between the check and the
    insert, so two requests cannot both win.
    """

    def __init__(self) -> None:
        self._active: dict[UUID, _RunClaim] = {}

    def claim(self, conversation_id: UUID) -> _RunClaim | None:
        """Take the conversation's slot, or ``None`` if a run already holds it."""
        if conversation_id in self._active:
            return None
        claim = _RunClaim(conversation_id, self)
        self._active[conversation_id] = claim
        return claim

    def is_active(self, conversation_id: UUID) -> bool:
        return conversation_id in self._active

    def _drop(self, claim: _RunClaim) -> None:
        # Only the claim holding the slot may free it: a late release from a
        # finished run must not evict the run that has since replaced it.
        if self._active.get(claim.conversation_id) is claim:
            del self._active[claim.conversation_id]


_active_runs = _ConversationRunRegistry()


def _claim_conversation_run(conversation_id: UUID) -> _RunClaim:
    """Claim the conversation for this request or raise 409.

    Call after the ownership check (a non-owner keeps seeing 404, never a
    hint that someone is streaming) and before ``prepare_run`` (a rejected
    turn must leave no user message behind).
    """
    claim = _active_runs.claim(conversation_id)
    if claim is None:
        logger.warning("chat_stream_conflict", conversation_id=str(conversation_id))
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_STREAM_CONFLICT_DETAIL,
        )
    return claim


def _encode_ui_message_chunk(payload: dict[str, Any]) -> str:
    """Encode a Vercel AI SDK v5 UIMessageStream chunk as an SSE ``data:`` frame.

    Payload must validate against ``uiMessageChunkSchema`` in the ai@6 client;
    otherwise the client's Zod parse throws. Known shapes we emit:
        - ``{"type":"error","errorText":"..."}``
        - ``{"type":"data-<name>","data":{...},"transient":bool}``

    ``ensure_ascii=False`` keeps user-visible unicode (ellipsis, accents,
    emoji, non-ASCII driver names) as real UTF-8 bytes instead of
    ``\\uXXXX`` escapes — smaller payloads and readable in devtools /
    tcpdump. Compact separators skip cosmetic whitespace on every frame.
    """
    return (
        "data: "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        + "\n\n"
    )


def _outcome_to_text(fname: str, outcome: ExtractOutcome) -> str:
    """Format an ``ExtractOutcome`` as a text block for the SubmitMessage."""
    if isinstance(outcome, Extracted):
        return f'[File: "{fname}"]\n{outcome.text}'
    if isinstance(outcome, Summarized):
        return (
            f'[File: "{fname}" — summarized from '
            f"{outcome.original_chars} to {outcome.summary_chars} chars]\n"
            f"{outcome.summary}"
        )
    if isinstance(outcome, Rejected):
        return f'[File: "{fname}" — {outcome.reason}]'
    assert_never(outcome)


def _outcome_to_metadata(outcome: ExtractOutcome) -> dict[str, Any]:
    """Serialize an outcome to the JSON blob persisted on ``attachments[i]``."""
    if isinstance(outcome, Extracted):
        return {
            "outcome": "extracted",
            "extractor": outcome.extractor,
            "original_chars": outcome.original_chars,
        }
    if isinstance(outcome, Summarized):
        return {
            "outcome": "summarized",
            "extractor": outcome.extractor,
            "original_chars": outcome.original_chars,
            "summary_chars": outcome.summary_chars,
            "model": outcome.model,
        }
    if isinstance(outcome, Rejected):
        return {
            "outcome": "rejected",
            "extractor": outcome.extractor,
            "reason": outcome.reason,
        }
    assert_never(outcome)


async def _attach_extraction_metadata(
    db: AsyncSession,
    user_message_id: UUID,
    per_file_metadata: list[dict[str, Any] | None],
    offers: list[ChatFileOffer | None] | None = None,
) -> None:
    """Merge per-file extraction outcomes and file offers into the user message.

    Index correspondence with ``attachments`` is by construction: all three are
    built from the same request-side ``files`` list. No-op when there is
    nothing to merge or the message has no attachments.

    The offer's reference and S3 key are written here, before the agent runs,
    because this row is how a *later* turn resolves the same file — the model
    is allowed to act on an attachment several messages after it arrived, and
    by then the bytes this request holds are gone.
    """
    offers = offers or [None] * len(per_file_metadata)
    if not any(m is not None for m in per_file_metadata) and not any(offers):
        return

    msg = await ChatMessage.find(db, user_message_id)
    if msg is None or not msg.attachments:
        return

    if len(msg.attachments) != len(per_file_metadata):
        # Invariant broken — count mismatch would silently drop extraction
        # data. Log and skip rather than corrupt the message.
        logger.warning(
            "chat_extraction_metadata_length_mismatch",
            user_message_id=str(user_message_id),
            attachments_len=len(msg.attachments),
            metadata_len=len(per_file_metadata),
        )
        return

    if len(offers) != len(msg.attachments):
        # Same invariant as above, for the same reason — a mismatch here would
        # attach one file's reference to another file's row.
        logger.warning(
            "chat_offer_metadata_length_mismatch",
            user_message_id=str(user_message_id),
            attachments_len=len(msg.attachments),
            offers_len=len(offers),
        )
        offers = [None] * len(msg.attachments)

    updated: list[dict[str, Any]] = []
    for att, extraction, offer in zip(
        msg.attachments, per_file_metadata, offers, strict=True
    ):
        merged = dict(att)
        if extraction is not None:
            merged["extraction"] = extraction
        if offer is not None:
            # Under their own keys: ``filename`` and ``mediaType`` are what the
            # browser renders the attachment chip from, and the stored copy has
            # been sanitized for an S3 key. Overwriting them would rename the
            # user's file in the transcript to make a storage detail fit.
            merged["reference"] = offer.reference
            merged["s3_key"] = offer.s3_key
            merged["stored_filename"] = offer.filename
            merged["stored_mime"] = offer.mime
        updated.append(merged)

    msg.attachments = updated
    await msg.save(db)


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


async def _build_submit_message(
    run: PreparedRun,
    file_parts: list[FilePartInput] | None,
    *,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    db: AsyncSession | None = None,
    client_id: int | None = None,
    user_id: int | None = None,
) -> tuple[SubmitMessage, list[dict[str, Any] | None], list[ChatFileOffer | None]]:
    """Build a Vercel AI ``SubmitMessage`` carrying the user prompt + files.

    Returns the message, a parallel list of per-file extraction metadata dicts
    (``None`` when the file was passed through as a ``FileUIPart``), and a
    parallel list of file offers — the references the agent's upload tools
    resolve back to bytes.

    Reading a file and *sending* it are two different capabilities and both are
    served here: the extraction below puts a file's text in front of the model,
    while the offer gives it a handle it can pass to a tool. A model that has
    read a scanned cab card still cannot reproduce the file, which is why the
    note matters even for an attachment that extracted cleanly.

    ``db`` / ``client_id`` / ``user_id`` are forwarded to ``extract_for_chat``
    so the big-file summarizer's LLM tokens land in ``usage_records`` under
    the carrier's Molly credit budget. Global (client_id=None) conversations
    skip the billing side-effect.
    """
    # pydantic_ai.ui is a heavy import chain — defer to call time so the
    # module load cost stays out of the FastAPI startup path.
    from pydantic_ai.ui.vercel_ai.request_types import (  # noqa: PLC0415
        FileUIPart,
        SubmitMessage,
        TextUIPart,
        UIMessage,
    )

    settings = _settings_module.get_settings()
    budget = ExtractBudget(
        char_budget=settings.CHAT_EXTRACT_BUDGET_CHARS,
        summary_target_chars=settings.CHAT_SUMMARY_TARGET_CHARS,
        hard_bytes_cap=_EXTRACT_HARD_BYTES_CAP,
    )

    parts: list[Any] = []
    if run.iter_message:
        parts.append(TextUIPart(text=run.iter_message))

    per_file_metadata: list[dict[str, Any] | None] = []
    offers: list[ChatFileOffer | None] = []
    if file_parts:
        offers = await offer_chat_files(
            file_parts,
            client_id=client_id,
            conversation_id=run.conversation_id,
        )
        extract_sem = asyncio.Semaphore(_EXTRACT_CONCURRENCY)

        async def _run_one(fp: FilePartInput) -> ExtractOutcome | None:
            # Skip semaphore for pass-through files (images, PDFs) — they
            # return immediately without holding a slot.
            if not is_extractable(fp.mediaType):
                return None
            async with extract_sem:
                return await extract_for_chat(
                    url=fp.url,
                    mime=fp.mediaType,
                    filename=fp.filename or "file",
                    budget=budget,
                    question_hint=run.user_message or None,
                    on_progress=on_progress,
                    db=db,
                    carrier_id=client_id,
                    user_id=user_id,
                )

        outcomes = await asyncio.gather(*(_run_one(fp) for fp in file_parts))

        for fp, outcome, offer in zip(file_parts, outcomes, offers, strict=True):
            fname = fp.filename or "file"
            if offer is not None:
                # Before the file's own part, so the reference reads as
                # belonging to what follows it.
                parts.append(TextUIPart(text=note_block(offer)))
            if outcome is None:
                parts.append(
                    FileUIPart(
                        media_type=fp.mediaType,
                        url=fp.url,
                        filename=fp.filename,
                    )
                )
                per_file_metadata.append(None)
                continue

            parts.append(TextUIPart(text=_outcome_to_text(fname, outcome)))
            per_file_metadata.append(_outcome_to_metadata(outcome))

    # Fallback: if somehow both are empty, send empty text to avoid an
    # empty parts list (the request validator should already prevent this).
    if not parts:
        parts.append(TextUIPart(text=""))

    submit = SubmitMessage(
        id=str(uuid4()),
        messages=[
            UIMessage(
                id=str(uuid4()),
                role="user",
                parts=parts,
            )
        ],
    )
    return submit, per_file_metadata, offers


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


class ConversationRead(BaseModel):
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


#: ``kind`` of an approval card stored in ``ChatMessage.attachments`` beside the
#: files a turn handed over; ``_message_read`` returns the two apart.
ACTION_CARD_KIND = "agent_action"


def _message_read(m: ChatMessage) -> MessageRead:
    """A stored message as the client reads it: its files and its approval cards."""
    files: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []
    for entry in m.attachments or []:
        if isinstance(entry, dict) and entry.get("kind") == ACTION_CARD_KIND:
            cards.append({k: v for k, v in entry.items() if k != "kind"})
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
    )


class FilePartInput(BaseModel):
    """A file attachment in Vercel AI SDK ``FileUIPart`` format.

    Files are sent as base64 data-URLs (``data:<mediaType>;base64,…``) or
    HTTP(S) URLs pointing to hosted assets.
    """

    mediaType: str  # noqa: N815  — camelCase to match Vercel AI SDK convention
    filename: str | None = None
    url: str  # data URL or HTTP URL


class PageContext(BaseModel):
    """Which page the web chat user is currently viewing.

    Sent with every stream request so the support sub-agent can say "you're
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
        max_length=10,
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


class GlobalConversationRead(BaseModel):
    id: UUID
    user_id: int
    title: str | None
    model_spec: str | None
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime | None
    last_message_at: datetime | None = None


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


# ── Conversation endpoints ────────────────────────────────────────────────────


@conversation_router.post("", response_model=ConversationRead, status_code=201)
async def create_conversation(
    body: ConversationCreate,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> Any:
    """Create a new conversation thread for the current user."""
    assert client.id is not None  # always populated for fetched rows
    assert current_user.id is not None
    conv = ChatConversation(
        client_id=client.id,
        user_id=current_user.id,
        title=body.title,
    )
    await conv.save(db)
    logger.info("chat_conversation_created", conversation_id=str(conv.id))
    return ConversationRead(
        id=conv.id,
        title=conv.title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@conversation_router.get("", response_model=list[ConversationRead])
async def list_conversations(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List the current user's non-archived conversations for this client.

    Only conversations with at least one message, newest activity first.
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
    return [
        ConversationRead(
            id=c.id,
            title=title,
            model_spec=c.model_spec,
            archived_at=c.archived_at,
            created_at=c.created_at,
            updated_at=c.updated_at,
            last_message_at=last_at,
        )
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
    conv = await _get_conversation_or_404(
        db, conversation_id, client.id, current_user.id
    )
    rows = await _conversation_rows(
        db, ChatConversation.id == conv.id, only_with_messages=False
    )
    # Empty only if it was deleted between the two reads: answer from the row
    # already held rather than raising.
    _, last_at, title = rows[0] if rows else (conv, None, conv.title)
    return ConversationRead(
        id=conv.id,
        title=title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        last_message_at=last_at,
    )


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
    await _get_conversation_or_404(db, conversation_id, client.id, current_user.id)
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
    Anti-buffering response headers are set inside
    ``_build_streaming_response``.

    The orchestrator Agent is a process-global singleton — it is used directly
    without any context manager.  The producer/consumer queue pattern is
    retained so the streaming generator remains isolated inside its own task.
    """
    # Only the streaming endpoint actually calls into fleetmule_agents.
    _require_agents_configured()

    await _get_conversation_or_404(db, conversation_id, client.id, current_user.id)

    # Enforce monthly AI chat credit limit before starting the agent run.
    # Usage service is guarded: enforcement activates once the
    # feat/usage-limits core branch is merged and the module is installed.
    try:
        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_MOLLY_AGENT,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            check_credit_limit,
        )

        allowed, _used, _limit = await check_credit_limit(
            db, client.id, CATEGORY_MOLLY_AGENT
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Monthly AI chat credit limit reached. Please contact your administrator.",
            )
    except ImportError:
        pass  # Usage service not yet installed — skip enforcement.

    run_claim = _claim_conversation_run(conversation_id)
    try:
        service = ChatService()
        run = await service.prepare_run(
            db=db,
            client_id=client.id,
            user=current_user,
            conversation_id=conversation_id,
            message=body.message,
            files=[
                {"filename": f.filename or "", "mediaType": f.mediaType}
                for f in body.files
            ]
            if body.files
            else None,
        )

        return _build_streaming_response(
            db,
            service,
            run,
            file_parts=body.files,
            client_id=client.id,
            user_id=current_user.id,
            page_context=body.context,
            run_claim=run_claim,
        )
    except BaseException:
        # Nothing is streaming if we never got a response out the door — the
        # producer task that would otherwise release the claim does not exist.
        run_claim.release()
        raise


@conversation_router.delete("/{conversation_id}", status_code=204)
async def archive_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> None:
    """Soft-archive a conversation (sets archived_at)."""
    conv = await _get_conversation_or_404(
        db, conversation_id, client.id, current_user.id
    )
    conv.archived_at = datetime.now(UTC)
    await conv.save(db)
    logger.info("chat_conversation_archived", conversation_id=str(conversation_id))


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


# ── Global conversation endpoints (any authenticated user) ───────────────────
#
# These are parallel to the client-scoped endpoints but require no client_id.
# Conversations are scoped by user_id instead of client_id.
# client_id IS NULL on all global conversations.
#
# All authenticated users may create and manage their own global conversations.
# Specifying a ``user_id`` that differs from the requesting user returns 403 —
# creating conversations on behalf of another user is not permitted.


@global_conversation_router.post(
    "/conversations", response_model=GlobalConversationRead, status_code=201
)
async def create_global_conversation(
    body: GlobalConversationCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Create a new global (client-agnostic) conversation.

    Available to any authenticated user. Users may only create conversations
    for themselves — specifying a different ``user_id`` returns 403.
    """
    assert current_user.id is not None
    is_admin = current_user.role in (SystemRoleEnum.super_admin, SystemRoleEnum.admin)
    if body.user_id is not None and body.user_id != current_user.id and not is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot create conversations on behalf of other users",
        )
    target_user_id = body.user_id if body.user_id is not None else current_user.id
    conv = ChatConversation(
        client_id=None,
        user_id=target_user_id,
        title=body.title,
    )
    await conv.save(db)
    logger.info(
        "global_chat_conversation_created",
        conversation_id=str(conv.id),
        user_id=target_user_id,
    )
    return GlobalConversationRead(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@global_conversation_router.get(
    "/conversations", response_model=list[GlobalConversationRead]
)
async def list_global_conversations(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    include_archived: bool = Query(default=False),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List current user's global conversations (client_id IS NULL).

    Only conversations with at least one message, newest activity first.
    Archived conversations are excluded unless ``include_archived=true`` is passed.
    """
    where = [
        ChatConversation.client_id.is_(None),
        ChatConversation.user_id == current_user.id,
    ]
    if not include_archived:
        where.append(ChatConversation.archived_at.is_(None))
    rows = await _conversation_rows(
        db, *where, only_with_messages=True, limit=limit, offset=offset
    )
    return [
        GlobalConversationRead(
            id=c.id,
            user_id=c.user_id,
            title=title,
            model_spec=c.model_spec,
            archived_at=c.archived_at,
            created_at=c.created_at,
            updated_at=c.updated_at,
            last_message_at=last_at,
        )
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
    """Fetch a single global conversation by ID."""
    conv = await _get_global_conversation_or_404(db, conversation_id, current_user.id)
    rows = await _conversation_rows(
        db, ChatConversation.id == conv.id, only_with_messages=False
    )
    # Empty only if it was deleted between the two reads: answer from the row
    # already held rather than raising.
    _, last_at, title = rows[0] if rows else (conv, None, conv.title)
    return GlobalConversationRead(
        id=conv.id,
        user_id=conv.user_id,
        title=title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        last_message_at=last_at,
    )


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
    """List messages in a global conversation, oldest first."""
    await _get_global_conversation_or_404(db, conversation_id, current_user.id)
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
    """SSE streaming endpoint for global conversations (Vercel AI SDK format).

    Identical contract to the client-scoped stream endpoint but operates on
    conversations with ``client_id IS NULL``.
    """
    _require_agents_configured()

    await _get_global_conversation_or_404(db, conversation_id, current_user.id)

    run_claim = _claim_conversation_run(conversation_id)
    try:
        service = ChatService()
        run = await service.prepare_run(
            db=db,
            client_id=None,
            user=current_user,
            conversation_id=conversation_id,
            message=body.message,
            files=[
                {"filename": f.filename or "", "mediaType": f.mediaType}
                for f in body.files
            ]
            if body.files
            else None,
        )

        return _build_streaming_response(
            db,
            service,
            run,
            file_parts=body.files,
            user_id=current_user.id,
            page_context=body.context,
            run_claim=run_claim,
        )
    except BaseException:
        run_claim.release()
        raise


@global_conversation_router.delete("/conversations/{conversation_id}", status_code=204)
async def archive_global_conversation(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Soft-archive a global conversation (sets archived_at)."""
    conv = await _get_global_conversation_or_404(db, conversation_id, current_user.id)
    conv.archived_at = datetime.now(UTC)
    await conv.save(db)
    logger.info(
        "global_chat_conversation_archived", conversation_id=str(conversation_id)
    )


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


# ── Streaming helpers ─────────────────────────────────────────────────────────


def _build_streaming_response(
    db: AsyncSession,
    service: ChatService,
    run: PreparedRun,
    file_parts: list[FilePartInput] | None = None,
    client_id: int | None = None,
    user_id: int | None = None,
    page_context: PageContext | None = None,
    run_claim: _RunClaim | None = None,
) -> StreamingResponse:
    """Build a ``StreamingResponse`` that streams Vercel AI SSE frames.

    Uses a producer/consumer queue pattern: the producer task runs the
    ``VercelAIAdapter`` stream and pushes SSE frames into an asyncio.Queue;
    the Starlette ``StreamingResponse`` consumer iterates from the queue.
    The global orchestrator Agent does not require per-request enter/exit —
    it is used directly without any context manager.

    Args:
        db: Async database session (shared with the producer task).
        service: The ``ChatService`` instance for result persistence.
        run: A ``PreparedRun`` dataclass from ``ChatService.prepare_run()``.
        file_parts: Optional user-uploaded attachments to inline into the
            first UI message (images, PDFs, spreadsheets).
        client_id: Owning carrier id; forwarded to ``persist_result`` so
            the assistant message is scoped correctly. ``None`` for global
            (non-carrier) conversations.
        user_id: Owning user id; forwarded to ``persist_result`` for the
            same reason.
        page_context: The page the web chat user is currently viewing, if
            the client sent one. Backfilled onto
            ``PlatformDeps.current_path`` (pathname only — never ``search``)
            for older-pin safety.
        run_claim: The conversation's run slot taken by the endpoint. Released
            when the producer task ends, however it ends, so a follow-up turn
            is accepted the moment this one is over and not before.
    """
    from pydantic_ai.exceptions import UsageLimitExceeded  # noqa: PLC0415
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter  # noqa: PLC0415

    # Bounded queue: applies backpressure on the producer when the consumer
    # stalls. Sentinel: None signals end-of-stream to the consumer.
    queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=_STREAM_QUEUE_MAX)
    conversation_id = run.conversation_id

    stream_started = time.monotonic()
    metrics: _StreamMetrics = {
        "first_frame_ms": None,
        "first_model_frame_ms": None,
        "heartbeat_count": 0,
        "disconnected": False,
    }

    # Tracks the last snippet emitted so identical follow-up frames get
    # dropped. Necessary because fleetmule_agents streams the *growing* accumulated
    # text on every delta — once it exceeds the truncation cap, every
    # subsequent frame produces the same truncated snippet.
    last_narration_snippet = ""

    # Merged onto the assistant message's ``attachments`` column at
    # end-of-stream so a page reload re-renders the cards from the DB.
    emitted_file_cards: list[dict[str, str]] = []

    # Approval cards for actions Molly asked the person in this conversation to
    # decide, one per action. Persisted beside the file cards.
    emitted_action_cards: list[dict[str, Any]] = []

    # Dedupe guard: ``get_task_guide`` may be called more than once for the
    # same guide within a single turn (e.g. the model re-checks itself); the
    # UI only needs the card once per stream. Persistence of the card is out
    # of scope for phase 1 — the assistant message's markdown numbered steps
    # (already required for Telegram) are what survives a page reload.
    emitted_guide_cards: list[dict[str, Any]] = []

    async def _emit_narration(text: str) -> None:
        """Push a Vercel AI v5 ``data-narration`` UIMessageStream chunk.

        Payload shape matches ``uiMessageChunkSchema`` in ai@6:
            {"type":"data-narration","data":{"text":"..."},"transient":true}

        ``transient=true`` tells the client not to persist the payload onto
        the assistant message — the frontend renders it as a compact chip
        that dissolves when the model's real content arrives.

        Propagates ``CancelledError`` from ``queue.put`` so the outer
        sub-agent run winds down alongside a cancelled client request.
        """
        nonlocal last_narration_snippet
        snippet = text.strip()
        if not snippet:
            return
        if len(snippet) > _NARRATION_MAX_CHARS:
            snippet = snippet[: _NARRATION_MAX_CHARS - 1] + "…"
        if snippet == last_narration_snippet:
            return
        last_narration_snippet = snippet
        await queue.put(
            _encode_ui_message_chunk(
                {
                    "type": "data-narration",
                    "data": {"text": snippet},
                    "transient": True,
                }
            )
        )

    async def _emit_file_card(payload: dict[str, Any]) -> None:
        """Push a Vercel AI v5 ``data-file-card`` chunk with a downloadable file.

        Payload must be a dict with non-empty string ``filename``, ``mime``
        and ``signed_url``; anything else is logged and dropped so a
        misbehaving tool can't sink the whole stream.

        ``transient=True`` tells the SDK not to buffer the payload onto the
        assistant ``UIMessage.data`` list — clients render mid-stream cards
        from their own accumulator and reload the persisted copy from the
        DB when the stream ends.
        """
        if not isinstance(payload, dict):
            logger.warning(
                "chat_file_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="not_a_dict",
                payload_type=type(payload).__name__,
            )
            return
        filename = payload.get("filename")
        mime = payload.get("mime")
        signed_url = payload.get("signed_url")
        if not all(isinstance(v, str) and v for v in (filename, mime, signed_url)):
            logger.warning(
                "chat_file_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="missing_or_bad_fields",
                keys=sorted(str(k) for k in payload),
            )
            return
        card = {"filename": filename, "mime": mime, "signed_url": signed_url}
        emitted_file_cards.append(card)
        await queue.put(
            _encode_ui_message_chunk(
                {
                    "type": "data-file-card",
                    "data": card,
                    "transient": True,
                }
            )
        )

    async def _emit_action_card(payload: dict[str, Any]) -> None:
        """Push a Vercel AI v5 ``data-action-card`` chunk for an action awaiting approval.

        ``fleetmule_agents`` calls ``deps.action_card_callback`` with the gate's
        answer when a write Molly makes is held for approval — the body the
        policy middleware answers with. ``action_id`` and ``carrier_id`` (ints)
        and ``code``, ``status``, ``mode`` and ``summary`` (non-empty strings)
        are required; anything else is logged and dropped so a misbehaving tool
        can't sink the whole stream.

        One card per action: the same proposal returned again replaces its
        card. Persisted with the file cards (see ``_on_complete``) so a reload
        shows it, while the browser reads the action's live state by id.
        """
        if not isinstance(payload, dict):
            logger.warning(
                "chat_action_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="not_a_dict",
                payload_type=type(payload).__name__,
            )
            return
        ids = [payload.get("action_id"), payload.get("carrier_id")]
        texts = [payload.get(key) for key in ("code", "status", "mode", "summary")]
        if not all(
            isinstance(value, int) and not isinstance(value, bool) for value in ids
        ) or not all(isinstance(value, str) and value for value in texts):
            logger.warning(
                "chat_action_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="missing_or_bad_fields",
                keys=sorted(str(k) for k in payload),
            )
            return

        def _optional_text(key: str) -> str | None:
            value = payload.get(key)
            return value if isinstance(value, str) else None

        warning = payload.get("duplicate_warning")
        card = {
            "action_id": payload["action_id"],
            "carrier_id": payload["carrier_id"],
            "code": payload["code"],
            "status": payload["status"],
            "mode": payload["mode"],
            "summary": payload["summary"],
            "message": _optional_text("message") or "",
            "expires_at": _optional_text("expires_at"),
            "execute_after": _optional_text("execute_after"),
            "duplicate_warning": warning if isinstance(warning, dict) else None,
        }
        emitted_action_cards[:] = [
            c for c in emitted_action_cards if c["action_id"] != card["action_id"]
        ]
        emitted_action_cards.append(card)
        await queue.put(
            _encode_ui_message_chunk(
                {
                    "type": "data-action-card",
                    "data": card,
                    "transient": True,
                }
            )
        )

    async def _emit_credential_prompt(payload: dict[str, Any]) -> str:
        """Push a ``data-credential-prompt`` chunk carrying a setup link.

        Web chat has no bot layer to step in front of the model for one
        message, so the single-use link *is* this surface's answer: the
        password is typed into a page instead of into the conversation, and
        never crosses the chat transport at all.

        Returns the line the agent relays. Always transient and never persisted
        onto the assistant message: a bearer capability to set this carrier's
        portal password must not survive in a conversation anyone reloads —
        unlike the file and action cards beside it, which are meant to.

        A malformed payload is refused rather than dropped: every other emitter
        here logs and returns, because losing a card costs a render. Losing
        this one costs the person the only way they had to answer, while the
        model tells them they were asked.
        """
        setup_url = payload.get("setup_url") if isinstance(payload, dict) else None
        portal = payload.get("portal") if isinstance(payload, dict) else None
        if not isinstance(setup_url, str) or not isinstance(portal, str) or not portal:
            logger.warning(
                "chat_credential_prompt_invalid_payload",
                conversation_id=str(conversation_id),
                keys=sorted(str(k) for k in payload)
                if isinstance(payload, dict)
                else [],
            )
            return (
                "[ERROR:PROMPT_FAILED] I couldn't put a secure prompt in front "
                "of them. Ask them to add the login under Settings → "
                "Credentials."
            )
        await queue.put(
            _encode_ui_message_chunk(
                {
                    "type": "data-credential-prompt",
                    "data": {
                        "portal": portal,
                        "setup_url": setup_url,
                        "fields": [str(f) for f in (payload.get("fields") or []) if f],
                        "expires_at": payload.get("expires_at"),
                    },
                    "transient": True,
                }
            )
        )
        return (
            f"I've put a secure {portal} sign-in form in this chat — it opens "
            "once, expires shortly, and what they type goes straight to the "
            "vault. I never see it. Tell them to use that rather than typing "
            "it here."
        )

    async def _emit_guide_card(payload: dict[str, Any]) -> None:
        """Push a Vercel AI v5 ``data-guide`` chunk for an interactive guide.

        ``get_task_guide`` (support sub-agent, fleetmule-agents) calls
        ``deps.guide_callback`` with a superset payload —
        ``{guide_id, title, start_url, steps:[{n, screen_id, screen_title,
        action_id, label, text, url|null, needs?, permission?}]}`` — which is
        passed through unchanged after validation; this route never reshapes
        it. Only ``guide_id`` (non-empty str), ``title`` (non-empty str) and
        a non-empty ``steps`` list — each step a dict with an int ``n`` and a
        str ``text`` — are required; anything else is logged and dropped so
        a misbehaving tool can't sink the whole stream.

        Deduped per stream on ``guide_id``: a guide already emitted this
        turn is not re-sent, matching the file-card accumulator's shape.

        ``transient=True`` — same rationale as ``_emit_file_card``: phase 1
        persistence is the markdown numbered steps already required for
        Telegram, not the card itself (deferred to a later core change).
        """
        if not isinstance(payload, dict):
            logger.warning(
                "chat_guide_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="not_a_dict",
                payload_type=type(payload).__name__,
            )
            return
        guide_id = payload.get("guide_id")
        title = payload.get("title")
        steps = payload.get("steps")
        if not isinstance(guide_id, str) or not guide_id:
            logger.warning(
                "chat_guide_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="missing_or_bad_guide_id",
                keys=sorted(str(k) for k in payload),
            )
            return
        if not isinstance(title, str) or not title:
            logger.warning(
                "chat_guide_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="missing_or_bad_title",
                guide_id=guide_id,
            )
            return
        if not isinstance(steps, list) or not steps:
            logger.warning(
                "chat_guide_card_invalid_payload",
                conversation_id=str(conversation_id),
                reason="missing_or_empty_steps",
                guide_id=guide_id,
            )
            return
        for step in steps:
            if (
                not isinstance(step, dict)
                or not isinstance(step.get("n"), int)
                or not isinstance(step.get("text"), str)
                or not step.get("text")
            ):
                logger.warning(
                    "chat_guide_card_invalid_payload",
                    conversation_id=str(conversation_id),
                    reason="bad_step",
                    guide_id=guide_id,
                )
                return
        if any(c.get("guide_id") == guide_id for c in emitted_guide_cards):
            return
        emitted_guide_cards.append(payload)
        await queue.put(
            _encode_ui_message_chunk(
                {
                    "type": "data-guide",
                    "data": payload,
                    "transient": True,
                }
            )
        )

    # Wire the streaming callbacks onto PlatformDeps so fleetmule_agents can
    # stream sub-agent narration and hand file cards back to the UI. Mutating
    # in place is safe: prepare_run() constructs PlatformDeps with both
    # callbacks unset and each request gets its own instance. Only overwrite
    # when unset — respect any callback a future caller may install.
    if run.platform_deps.progress_callback is None:
        run.platform_deps.progress_callback = _emit_narration
    if run.platform_deps.attachment_callback is None:
        run.platform_deps.attachment_callback = _emit_file_card

    # The Tier-2 REST tools refuse to run unless both an API base URL and a bot
    # key are present. ``prepare_run()`` supplies only the URL, so on this path
    # every one of them returns "the Fleetmule API connection is not configured"
    # — and because those tools shadow in-process equivalents for drivers and
    # documents, whether a turn works depends on which of the two the model
    # happens to reach for. The scheduled-task runner already pairs the key with
    # the URL for exactly this reason; supplying it here brings interactive chat
    # in line. Left alone when already set, matching the callbacks above, and
    # harmless when the deployment has no key configured: the tools then refuse
    # as they do today rather than authenticating with an empty secret.
    if not getattr(run.platform_deps, "bot_api_key", None):
        bot_key = _settings_module.get_settings().BOT_API_KEY.get_secret_value()
        if bot_key:
            run.platform_deps.bot_api_key = bot_key

    # get_app_link (support sub-agent) reads ``frontend_base_url`` straight
    # off deps and refuses with BAD_REQUEST when it's empty. prepare_run()
    # lives in fleetmule-core and does not supply it on this surface — the
    # tgbot surface sets it explicitly and works, this one never did. Same
    # backfill shape as bot_api_key above: only fill in when unset, so the
    # core fix (once it lands) wins instead of being overwritten here.
    if not getattr(run.platform_deps, "frontend_base_url", None):
        frontend_base_url = _settings_module.get_settings().FRONTEND_BASE_URL
        if frontend_base_url:
            run.platform_deps.frontend_base_url = frontend_base_url

    # Page-aware support: the web chat sends the pathname of the page the
    # user is currently viewing (see ``PageContext``) so the support
    # sub-agent's tools can say "you're already on Settings → Team" instead
    # of always sending a link. Only the pathname (never ``search``) is
    # handed to the agent; it is matched against the packaged route catalog
    # and never echoed back to the client. ``current_path`` postdates the
    # currently-pinned ``fleetmule-agents`` tag, so this is ``hasattr``-guarded
    # like ``bot_api_key``/``frontend_base_url`` above — deploying this route
    # before the agents pin bump lands is safe. Only fill in when unset, so
    # a caller-supplied value (or a future core default) is never overwritten.
    if (
        page_context is not None
        and hasattr(run.platform_deps, "current_path")
        and getattr(run.platform_deps, "current_path", None) is None
    ):
        run.platform_deps.current_path = page_context.pathname

    # Lets ``get_task_guide`` (support sub-agent) push an interactive
    # ``data-guide`` card down the SSE stream instead of only returning
    # numbered markdown steps. ``guide_callback`` postdates the
    # currently-pinned ``fleetmule-agents`` tag — same ``hasattr`` guard and
    # only-fill-when-unset rule as ``current_path`` above.
    if (
        hasattr(run.platform_deps, "guide_callback")
        and getattr(run.platform_deps, "guide_callback", None) is None
    ):
        run.platform_deps.guide_callback = _emit_guide_card

    # Lets a write Molly makes that waits on a person's approval put the card
    # in front of the person in this conversation. ``action_card_callback``
    # postdates the currently-pinned ``fleetmule-agents`` tag — same
    # ``hasattr`` guard and only-fill-when-unset rule as ``guide_callback``.
    if (
        hasattr(run.platform_deps, "action_card_callback")
        and getattr(run.platform_deps, "action_card_callback", None) is None
    ):
        run.platform_deps.action_card_callback = _emit_action_card

    # Lets ``start_portal_login_setup`` collect a portal password without it
    # entering the conversation: the link goes down the stream and the person
    # types into a page. ``credential_prompt_callback`` postdates the currently
    # pinned ``fleetmule-agents`` tag — same ``hasattr`` guard and
    # only-fill-when-unset rule as ``action_card_callback`` above. Without it
    # the tool is filtered off this surface entirely rather than offered and
    # then failed.
    if (
        hasattr(run.platform_deps, "credential_prompt_callback")
        and getattr(run.platform_deps, "credential_prompt_callback", None) is None
    ):
        run.platform_deps.credential_prompt_callback = _emit_credential_prompt

    # Lets the orchestrator hand a long job to the background worker instead
    # of making the user wait for it. Wired only with a known user and a
    # configured Redis (which backs both the job store and the task broker);
    # without the callback the tool returns a sentinel and the model does the
    # work inline, so an unconfigured deployment degrades rather than breaks.
    if (
        getattr(run.platform_deps, "background_submit_callback", None) is None
        and user_id is not None
        and _settings_module.get_settings().REDIS_URL
    ):

        async def _submit_background_task(title: str, task: str) -> str:
            from src.services.chat.background_tasks import (  # noqa: PLC0415
                submit_background_task,
            )

            # client_id is read from the live deps rather than captured: a
            # carrier chosen mid-turn (select_active_carrier mutates deps in
            # place) has to be the one the job runs against.
            return await submit_background_task(
                user_id=user_id,
                client_id=run.platform_deps.client_id,
                conversation_id=str(conversation_id),
                title=title,
                task=task,
            )

        run.platform_deps.background_submit_callback = _submit_background_task

    # Calendar connector: let delegate_to_calendar mint a short-lived Google
    # access token for this user mid-run. The callback opens its OWN session —
    # the run's session is owned by concurrently executing agent tools, and
    # AsyncSession is not safe for two coroutines to share.
    if (
        user_id is not None
        and getattr(run.platform_deps, "connector_token_provider", None) is None
    ):

        async def _mint_connector_token(provider: str) -> str | None:
            from fleetmule_core.db.session import AsyncSessionPool  # noqa: PLC0415
            from fleetmule_core.models.user_connection import (  # noqa: PLC0415
                ConnectorProvider,
            )

            from src.services import connector_token_service  # noqa: PLC0415

            try:
                provider_enum = ConnectorProvider(provider)
            except ValueError:
                return None
            async with AsyncSessionPool() as token_db:
                token = await connector_token_service.get_access_token(
                    token_db, user_id, provider_enum
                )
                await token_db.commit()
                return token

        run.platform_deps.connector_token_provider = _mint_connector_token

    # Imported here, not at module scope: every fleetmule_agents import in
    # this repo is deferred so the app stays importable when the pinned
    # agents version predates a new module.
    from fleetmule_agents.core.turn_note import (  # noqa: PLC0415
        mark_turn_failed,
        molly_turn_span,
    )

    async def _producer() -> None:
        # The outer span covers the run, the persist, and both tombstone
        # paths, so the trace id resolves at every usage-row write site and
        # the model-request spans group under one turn.
        with molly_turn_span("web", user_id=user_id, client_id=client_id):
            await _producer_inner()

    async def _producer_inner() -> None:
        """Drive the ``VercelAIAdapter`` run and push SSE frames into the queue.

        Runs as its own ``asyncio.Task`` so the Starlette response generator
        can cancel it cleanly on client disconnect. All exception paths write
        a terminal frame + persist an error tombstone (``prepare_run()`` has
        already persisted the user message) before signalling end-of-stream
        via the ``None`` sentinel.
        """
        try:
            # Instant-ack: get a first byte on the wire before any model call
            # so proxies flush their buffers and the browser sees activity
            # immediately. SSE comment is silently ignored by the client's
            # EventSourceParserStream.
            await queue.put(_INSTANT_ACK_FRAME)

            submit_msg, extraction_metadata, file_offers = await _build_submit_message(
                run,
                file_parts,
                on_progress=_emit_narration,
                db=db,
                client_id=client_id,
                user_id=user_id,
            )
            # The other half of the offer. Without a resolver on deps the
            # orchestrator hides every file-carrying tool
            # (``build_file_upload_tools`` filters on exactly this), so a model
            # told to file a document would have nothing to file it with.
            # Installed even when this turn carried no files: the model may act
            # on one from an earlier turn, which the resolver reads back out of
            # the conversation.
            if run.platform_deps.attached_file_resolver is None:
                run.platform_deps.attached_file_resolver = build_attached_file_resolver(
                    file_offers, conversation_id=conversation_id
                )
            # Persist extraction outcomes onto the user message's attachments
            # column. Best-effort — a failure here must not sink the stream.
            # On commit failure the async session is left in a faulted state,
            # so rollback before continuing or the assistant-message persist
            # in ``_on_complete`` would fail with the same error.
            # Read the attribute outside the try so the except handler below
            # can never itself raise (a handler-side AttributeError would
            # escape and sink the whole stream — see the v0.29.6 core
            # version-skew incident).
            user_message_id = getattr(run, "user_message_id", None)
            try:
                if user_message_id is None:
                    raise AttributeError(
                        "PreparedRun has no user_message_id — pinned "
                        "fleetmule-core version is missing the field"
                    )
                await _attach_extraction_metadata(
                    db, user_message_id, extraction_metadata, file_offers
                )
            except Exception:
                logger.warning(
                    "chat_extraction_metadata_persist_failed",
                    conversation_id=str(conversation_id),
                    user_message_id=str(user_message_id),
                    exc_info=True,
                )
                try:
                    await db.rollback()
                except Exception:
                    logger.debug(
                        "chat_extraction_metadata_rollback_error",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )

            adapter = VercelAIAdapter(
                agent=run.orchestrator,
                run_input=submit_msg,
                # The adapter's default, ``"server"``, installs pydantic-ai's
                # ``ReinjectSystemPrompt(replace_existing=True)`` on the run.
                # That capability drops every ``ModelRequest`` left with no
                # parts — and pydantic-ai's own empty-response recovery
                # re-enters the model with exactly such a request
                # (``ModelRequest(parts=[])``) when a leg answers with zero
                # parts, which gemini-2.5-flash does for some prompts
                # (finish_reason STOP, no content). The processed history then
                # ends in the empty ``ModelResponse`` and the run dies before
                # any further model call with ``UserError("Processed history
                # must end with a ModelRequest")`` — QA bug #7, "Where do I
                # invite someone to my team?" from the dashboard.
                #
                # ``"client"`` skips the capability, and nothing is lost: the
                # orchestrator carries its prompt as ``instructions`` (re-sent
                # on every request regardless of history) and has no
                # ``system_prompt`` to reinject; and the only UI message the
                # adapter ever sees is the one ``_build_submit_message``
                # composed from ``body.message`` — the browser's message list
                # never reaches this endpoint, so there is no client-authored
                # system prompt to strip either.
                manage_system_prompt="client",
            )

            async def _on_complete(result: Any) -> None:
                """Persist the assistant message + any emitted file cards."""
                try:
                    assistant_msg = await service.persist_result(
                        db=db,
                        conversation_id=conversation_id,
                        result=result,
                        client_id=client_id,
                        user_id=user_id,
                        platform_deps=run.platform_deps,
                    )
                except Exception:
                    logger.warning(
                        "chat_persist_result_failed",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )
                    return

                if not emitted_file_cards and not emitted_action_cards:
                    return
                # Stored shape matches the frontend ``ChatAttachment`` schema
                # so the DB refetch replaces the in-flight cards seamlessly.
                # Approval cards share the column, marked with ``kind``.
                try:
                    assistant_msg.attachments = [
                        {
                            "filename": c["filename"],
                            "mediaType": c["mime"],
                            "url": c["signed_url"],
                        }
                        for c in emitted_file_cards
                    ] + [
                        {**card, "kind": ACTION_CARD_KIND}
                        for card in emitted_action_cards
                    ]
                    await assistant_msg.save(db)
                except Exception:
                    logger.warning(
                        "chat_persist_attachments_failed",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )

            event_stream = adapter.build_event_stream()

            async def _on_run_error(error: Exception) -> AsyncIterator[Any]:
                """Log, mark, and tombstone a failure raised inside the run.

                ``UIEventStream.transform_stream`` catches every exception
                the agent run raises and hands it to ``on_error`` to become
                the client ``error`` chunk — so the ``except`` blocks below
                only ever see failures from *outside* the adapter. Without
                this hook a mid-run crash reached the browser as a toast
                carrying the raw exception text, persisted no assistant row,
                and left no server-side trace at all: the request logged
                ``chat_stream_completed`` with HTTP 200. Replaces the
                adapter's default (``ErrorChunk(str(error))``) so the wire
                text matches the paths below and never echoes internals.
                """
                from pydantic_ai.ui.vercel_ai.response_types import (  # noqa: PLC0415
                    ErrorChunk,
                )

                if isinstance(error, UsageLimitExceeded):
                    logger.warning(
                        "chat_usage_limit_exceeded",
                        conversation_id=str(conversation_id),
                    )
                    mark_turn_failed("usage_limit")
                    error_text = _USAGE_LIMIT_ERROR_TEXT
                else:
                    logger.error(
                        "chat_stream_failed",
                        conversation_id=str(conversation_id),
                        error_type=type(error).__name__,
                        exc_info=error,
                    )
                    mark_turn_failed("agent_run_error")
                    error_text = _GENERIC_ERROR_TEXT
                try:
                    await service.persist_error_tombstone(
                        db, conversation_id, client_id=client_id, user_id=user_id
                    )
                except Exception:
                    logger.warning(
                        "chat_error_tombstone_failed",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )
                yield ErrorChunk(error_text=error_text)

            # Instance override: ``transform_stream`` resolves ``self.on_error``
            # at call time, so this shadows the class method for this stream.
            event_stream.on_error = _on_run_error

            native_stream = adapter.run_stream_native(
                message_history=run.pydantic_history,
                deps=run.platform_deps,
                model=run.run_model,
            )
            transformed = event_stream.transform_stream(
                native_stream,
                on_complete=_on_complete,
            )
            async for chunk in event_stream.encode_stream(transformed):
                if metrics["first_model_frame_ms"] is None:
                    metrics["first_model_frame_ms"] = int(
                        (time.monotonic() - stream_started) * 1000
                    )
                await queue.put(chunk)

        except asyncio.CancelledError:
            # Client disconnect propagates here via consumer.finally.
            # Re-raise so the outer task ends in CANCELLED state.
            metrics["disconnected"] = True
            logger.info(
                "chat_stream_client_disconnect",
                conversation_id=str(conversation_id),
                elapsed_ms=int((time.monotonic() - stream_started) * 1000),
            )
            raise
        except UsageLimitExceeded:
            logger.warning(
                "chat_usage_limit_exceeded",
                conversation_id=str(conversation_id),
            )
            # Handled here rather than raised, so the span would otherwise
            # close green while the user saw a failure.
            mark_turn_failed("usage_limit")
            # v5 UIMessageStream error chunk; @ai-sdk/react surfaces the text
            # via useChat().error / onError.
            await queue.put(
                _encode_ui_message_chunk(
                    {"type": "error", "errorText": _USAGE_LIMIT_ERROR_TEXT}
                )
            )
            await service.persist_error_tombstone(
                db, conversation_id, client_id=client_id, user_id=user_id
            )
        except Exception:
            logger.error(
                "chat_stream_error",
                conversation_id=str(conversation_id),
                exc_info=True,
            )
            mark_turn_failed("stream_error")
            await queue.put(
                _encode_ui_message_chunk(
                    {"type": "error", "errorText": _GENERIC_ERROR_TEXT}
                )
            )
            await service.persist_error_tombstone(
                db, conversation_id, client_id=client_id, user_id=user_id
            )
        finally:
            # put_nowait can fail if the queue is full AND we were cancelled
            # mid-stream — safe to swallow; the consumer's cancellation is
            # what ends the stream in that case.
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    producer_task = asyncio.create_task(
        _producer(), name=f"chat-producer-{conversation_id}"
    )
    if run_claim is not None:
        # The claim lives exactly as long as the run: completed, failed, or
        # cancelled by a disconnect, the task's end is the run's end — the
        # assistant row or tombstone is already written by then. The consumer
        # releases synchronously once it has awaited the task (below); this
        # callback covers a response body that is never iterated at all.
        producer_task.add_done_callback(lambda _task: run_claim.release())

    async def _event_generator() -> AsyncIterator[str]:
        """Drain the queue to the client, emitting idle-keepalive SSE comments.

        On client disconnect Starlette closes this generator, which triggers
        the ``finally`` block to cancel the producer task. That cancellation
        propagates into pydantic-ai's ``encode_stream`` iterator and thereby
        into the orchestrator run — no leaked DB session, no burnt tokens.
        """
        try:
            while True:
                # Idle keepalive: if no frame arrives within the interval,
                # emit an SSE comment so proxies keep the connection open
                # and the client's read loop doesn't hit a read-timeout.
                # Comment lines are silently dropped by the client parser.
                try:
                    chunk = await asyncio.wait_for(
                        queue.get(), timeout=_KEEPALIVE_INTERVAL_SECONDS
                    )
                except TimeoutError:
                    metrics["heartbeat_count"] += 1
                    yield _HEARTBEAT_FRAME
                    continue
                if chunk is None:
                    break
                if metrics["first_frame_ms"] is None:
                    metrics["first_frame_ms"] = int(
                        (time.monotonic() - stream_started) * 1000
                    )
                yield chunk
        except asyncio.CancelledError:
            metrics["disconnected"] = True
            raise
        finally:
            if not producer_task.done():
                producer_task.cancel()
            try:
                await producer_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("chat_producer_cleanup_error", error=str(exc))
            if run_claim is not None:
                run_claim.release()
            logger.info(
                "chat_stream_completed",
                conversation_id=str(conversation_id),
                total_ms=int((time.monotonic() - stream_started) * 1000),
                **metrics,
            )

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            # ``no-transform`` tells CDNs (CloudFront, etc.) not to gzip the
            # stream — compression breaks progressive delivery because the
            # gzip framer buffers before flushing.  ``no-cache`` plus
            # ``X-Accel-Buffering: no`` covers nginx / ALB buffering.
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _get_conversation_or_404(
    db: AsyncSession,
    conversation_id: UUID,
    client_id: int | None,
    user_id: int | None,
) -> ChatConversation:
    """Fetch a conversation or raise 404.

    Enforces tenant + user ownership. Accepts ``int | None`` for ergonomic
    call sites (PK columns are typed as ``int | None`` in this codebase) but
    a ``None`` argument is treated as "no match" rather than "no filter".
    """
    if client_id is None or user_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    conv = await ChatConversation.find(db, conversation_id)
    if conv is None or conv.client_id != client_id or conv.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conv


async def _get_global_conversation_or_404(
    db: AsyncSession,
    conversation_id: UUID,
    user_id: int | None,
) -> ChatConversation:
    """Fetch a global (client_id IS NULL) conversation owned by user_id or raise 404.

    Enforces user ownership. A ``None`` user_id is treated as "no match".
    """
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    conv = await ChatConversation.find(db, conversation_id)
    if conv is None or conv.client_id is not None or conv.user_id != user_id:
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
