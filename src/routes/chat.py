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
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.models.user_chat_preference import UserChatPreference
from fleetmule_core.services.chat.chat_service import ChatService
from fleetmule_core.services.chat.models_registry import get_model_info
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import src.settings as _settings_module
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.utils.spreadsheet import (
    MAX_SPREADSHEET_BYTES,
    decode_data_url,
    extract_spreadsheet,
    is_spreadsheet_mime,
)

logger = structlog.get_logger(__name__)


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
    from src.main import is_agents_configured  # noqa: PLC0415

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
    title: str | None
    model_spec: str | None
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime | None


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
    attachments: list[dict[str, str]] | None = None


class FilePartInput(BaseModel):
    """A file attachment in Vercel AI SDK ``FileUIPart`` format.

    Files are sent as base64 data-URLs (``data:<mediaType>;base64,…``) or
    HTTP(S) URLs pointing to hosted assets.
    """

    mediaType: str  # noqa: N815  — camelCase to match Vercel AI SDK convention
    filename: str | None = None
    url: str  # data URL or HTTP URL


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
    """List the current user's non-archived conversations for this client."""
    stmt = (
        select(ChatConversation)
        .where(
            ChatConversation.client_id == client.id,
            ChatConversation.user_id == current_user.id,
            ChatConversation.archived_at.is_(None),
        )
        .order_by(ChatConversation.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    result = await db.exec(stmt)
    convs = result.all()
    return [
        ConversationRead(
            id=c.id,
            title=c.title,
            model_spec=c.model_spec,
            archived_at=c.archived_at,
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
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
    return ConversationRead(
        id=conv.id,
        title=conv.title,
        model_spec=conv.model_spec,
        archived_at=conv.archived_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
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
) -> Any:
    """List messages in a conversation, oldest first."""
    await _get_conversation_or_404(db, conversation_id, client.id, current_user.id)

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(limit)
        .offset(offset)
    )
    result = await db.exec(stmt)
    msgs = result.all()
    return [
        MessageRead(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            tool_name=m.tool_name,
            model_spec=m.model_spec,
            input_tokens=m.input_tokens,
            output_tokens=m.output_tokens,
            created_at=m.created_at,
            attachments=m.attachments,
        )
        for m in msgs
    ]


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

    Set ``Cache-Control: no-cache`` and ``X-Accel-Buffering: no`` so that
    nginx/CloudFront do not buffer the response.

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

    service = ChatService()
    run = await service.prepare_run(
        db=db,
        client_id=client.id,
        user=current_user,
        conversation_id=conversation_id,
        message=body.message,
        files=[
            {"filename": f.filename or "", "mediaType": f.mediaType} for f in body.files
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
    )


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

    Archived conversations are excluded unless ``include_archived=true`` is passed.
    """
    stmt = select(ChatConversation).where(
        ChatConversation.client_id.is_(None),
        ChatConversation.user_id == current_user.id,
    )
    if not include_archived:
        stmt = stmt.where(ChatConversation.archived_at.is_(None))
    stmt = stmt.order_by(ChatConversation.created_at.desc()).limit(limit).offset(offset)
    result = await db.exec(stmt)
    convs = result.all()
    return [
        GlobalConversationRead(
            id=c.id,
            user_id=c.user_id,
            title=c.title,
            model_spec=c.model_spec,
            archived_at=c.archived_at,
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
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
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageRead],
)
async def list_global_messages(
    conversation_id: UUID,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List messages in a global conversation, oldest first."""
    await _get_global_conversation_or_404(db, conversation_id, current_user.id)

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.asc())
        .limit(limit)
        .offset(offset)
    )
    result = await db.exec(stmt)
    msgs = result.all()
    return [
        MessageRead(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            tool_name=m.tool_name,
            model_spec=m.model_spec,
            input_tokens=m.input_tokens,
            output_tokens=m.output_tokens,
            created_at=m.created_at,
            attachments=m.attachments,
        )
        for m in msgs
    ]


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

    service = ChatService()
    run = await service.prepare_run(
        db=db,
        client_id=None,
        user=current_user,
        conversation_id=conversation_id,
        message=body.message,
        files=[
            {"filename": f.filename or "", "mediaType": f.mediaType} for f in body.files
        ]
        if body.files
        else None,
    )

    return _build_streaming_response(db, service, run, file_parts=body.files)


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
    run: Any,
    file_parts: list[FilePartInput] | None = None,
    client_id: int | None = None,
    user_id: int | None = None,
) -> StreamingResponse:
    """Build a ``StreamingResponse`` that streams Vercel AI SSE frames.

    Uses a producer/consumer queue pattern: the producer task runs the
    VercelAIAdapter stream and pushes SSE frames into an asyncio.Queue; the
    Starlette ``StreamingResponse`` consumer iterates from the queue.  The
    global orchestrator Agent does not require per-request enter/exit — it is
    used directly without any context manager.

    Args:
        db: Async database session (shared with the producer task).
        service: The ``ChatService`` instance for result persistence.
        run: A ``PreparedRun`` dataclass from ``ChatService.prepare_run()``.
    """
    from pydantic_ai.exceptions import UsageLimitExceeded  # noqa: PLC0415
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter  # noqa: PLC0415
    from pydantic_ai.ui.vercel_ai.request_types import (  # noqa: PLC0415
        FileUIPart,
        SubmitMessage,
        TextUIPart,
        UIMessage,
    )

    # Sentinel: None signals end-of-stream to the consumer.
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    conversation_id = run.conversation_id

    async def _producer() -> None:
        """Run the agent and push SSE frames into the queue."""
        user_msg_persisted = True  # prepare_run() already persisted the user msg
        try:
            # Build a minimal Vercel AI SubmitMessage carrying the user prompt.
            # The adapter's load_messages() will convert this into a
            # UserPromptPart that gets appended AFTER our DB message_history
            # inside run_stream_native().
            import uuid as _uuid  # noqa: PLC0415

            # Build the parts list: text (if non-empty) + file attachments.
            parts: list = []
            if run.iter_message:
                parts.append(TextUIPart(text=run.iter_message))
            if file_parts:
                # Upper bound for base64-encoded size (base64 is ~4/3 of
                # the original, plus a small margin for the data-URL header).
                _max_encoded = MAX_SPREADSHEET_BYTES * 4 // 3 + 256

                for fp in file_parts:
                    if is_spreadsheet_mime(fp.mediaType):
                        # Extract spreadsheet content as text for the LLM
                        fname = fp.filename or "file"
                        try:
                            if len(fp.url) > _max_encoded:
                                text = (
                                    f'[Spreadsheet: "{fname}" — '
                                    f"too large. Maximum supported size is "
                                    f"{MAX_SPREADSHEET_BYTES // (1024 * 1024)} MB.]"
                                )
                            else:
                                raw_bytes = decode_data_url(fp.url)
                                text = extract_spreadsheet(
                                    raw_bytes, fp.mediaType, fname
                                )
                                text = f'[Spreadsheet: "{fname}"]\n{text}'
                        except Exception:
                            logger.warning(
                                "spreadsheet_extraction_failed",
                                filename=fp.filename,
                                media_type=fp.mediaType,
                                exc_info=True,
                            )
                            text = (
                                f'[Spreadsheet: "{fname}" — '
                                f"could not be read. Please check the file "
                                f"format and try again.]"
                            )
                        parts.append(TextUIPart(text=text))
                    else:
                        parts.append(
                            FileUIPart(
                                media_type=fp.mediaType,
                                url=fp.url,
                                filename=fp.filename,
                            )
                        )
            # Fallback: if somehow both are empty, send empty text to avoid
            # an empty parts list (the validator should prevent this).
            if not parts:
                parts.append(TextUIPart(text=""))

            submit_msg = SubmitMessage(
                id=str(_uuid.uuid4()),
                messages=[
                    UIMessage(
                        id=str(_uuid.uuid4()),
                        role="user",
                        parts=parts,
                    )
                ],
            )

            adapter = VercelAIAdapter(
                agent=run.orchestrator,
                run_input=submit_msg,
            )

            async def _on_complete(result: Any) -> None:
                """Persist the assistant message once streaming completes."""
                try:
                    await service.persist_result(
                        db=db,
                        conversation_id=conversation_id,
                        result=result,
                        client_id=client_id,
                        user_id=user_id,
                    )
                except Exception:
                    logger.warning(
                        "chat_persist_result_failed",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )

            event_stream = adapter.build_event_stream()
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
                await queue.put(chunk)

        except UsageLimitExceeded:
            logger.warning(
                "chat_usage_limit_exceeded",
                conversation_id=str(conversation_id),
            )
            # Emit a Vercel AI error frame so the frontend can surface it.
            await queue.put(
                '3:"Usage limit reached for this session. Please start a new conversation."\n'
            )
            if user_msg_persisted:
                await service.persist_error_tombstone(db, conversation_id)
        except Exception:
            logger.error(
                "chat_stream_error",
                conversation_id=str(conversation_id),
                exc_info=True,
            )
            await queue.put('3:"An unexpected error occurred. Please try again."\n')
            if user_msg_persisted:
                await service.persist_error_tombstone(db, conversation_id)
        finally:
            queue.put_nowait(None)

    producer_task = asyncio.create_task(
        _producer(), name=f"chat-producer-{conversation_id}"
    )

    async def _event_generator():
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not producer_task.done():
                producer_task.cancel()
            try:
                await producer_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("chat_producer_cleanup_error", error=str(exc))

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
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
