"""Chat endpoints for the web AI assistant.

Routes:
  POST   /api/v1/clients/{client_id}/chat/conversations
  GET    /api/v1/clients/{client_id}/chat/conversations
  GET    /api/v1/clients/{client_id}/chat/conversations/{conversation_id}
  GET    /api/v1/clients/{client_id}/chat/conversations/{conversation_id}/messages
  POST   /api/v1/clients/{client_id}/chat/conversations/{conversation_id}/stream
  DELETE /api/v1/clients/{client_id}/chat/conversations/{conversation_id}

  GET    /api/v1/chat/models           (global — no client_id needed)
  GET    /api/v1/users/me/chat-preferences
  PATCH  /api/v1/users/me/chat-preferences

Routes are always registered but feature-gated at request time via the
``require_chat_enabled`` dependency.  When APP_CHAT_ENABLED=False the
dependency raises HTTP 404 so the feature is invisible to clients.
Registering unconditionally is necessary so that the routes exist in the test
application instance (which is created at import time before test fixtures
can override settings).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user_chat_preference import UserChatPreference
from fleetmule_core.services import user_service
from fleetmule_core.services.chat.chat_service import ChatService
from fleetmule_core.services.chat.models_registry import get_model_info
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import src.settings as _settings_module
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser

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


class StreamRequest(BaseModel):
    # Caps the user turn at 32 000 chars: well within all provider context
    # windows, prevents empty payloads from burning tokens, and rejects
    # megabyte-sized payloads before they reach the LLM or the DB column.
    message: str = Field(min_length=1, max_length=32_000)
    model_spec: str | None = None
    """Deprecated — ignored by the server.

    All requests use the fallback chain configured in
    ``src/settings/chat.py::CHAT_FALLBACK_CHAIN``.  This field is kept on the
    request body for back-compat so existing clients sending ``model_spec``
    do not receive a validation error (see ticket 48).
    """


class ModelReadItem(BaseModel):
    spec: str
    display_name: str
    provider: str
    is_default: bool
    supports_vision: bool
    supports_thinking: bool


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
    result = await db.execute(stmt)
    convs = result.scalars().all()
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
    result = await db.execute(stmt)
    msgs = result.scalars().all()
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
    """SSE streaming endpoint.

    Returns ``text/event-stream`` with lines of the form::

        data: {"type": "delta", "data": {"text": "..."}}\n\n
        data: {"type": "done",  "data": {"message_id": "...", "usage": {...}}}\n\n

    Set ``Cache-Control: no-cache`` and ``X-Accel-Buffering: no`` so that
    nginx/CloudFront do not buffer the response.
    """
    # Only the streaming endpoint actually calls into fleetmule_agents.
    # Return 503 (not 404) when the agents package failed to configure at
    # startup so health checks can distinguish a misconfiguration from a
    # feature-disabled deployment.
    _require_agents_configured()

    await _get_conversation_or_404(db, conversation_id, client.id, current_user.id)

    # model_spec is deprecated and ignored by the server (ticket 48).
    # The fallback chain in CHAT_FALLBACK_CHAIN is always used.

    service = ChatService()

    async def event_generator():
        async for event in service.stream(
            db=db,
            client_id=client.id,
            user=current_user,
            conversation_id=conversation_id,
            message=body.message,
            model_spec=None,
        ):
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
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
# Admin/super_admin users additionally may create conversations on behalf of
# another user by passing ``user_id`` in the create request body.


@global_conversation_router.post(
    "/conversations", response_model=GlobalConversationRead, status_code=201
)
async def create_global_conversation(
    body: GlobalConversationCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Create a new global (client-agnostic) conversation.

    Available to any authenticated user. ``user_id`` in the request body
    allows an admin to create on behalf of another user; non-admin callers
    may only create conversations for themselves and receive 403 if they
    attempt to specify a different ``user_id``.
    """
    assert current_user.id is not None
    # DP.7b: read admin status from junction table.
    is_admin = await user_service.has_admin_role(db, current_user)
    if body.user_id is not None and body.user_id != current_user.id and not is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admins may create conversations on behalf of other users",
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
    result = await db.execute(stmt)
    convs = result.scalars().all()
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
    result = await db.execute(stmt)
    msgs = result.scalars().all()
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
    """SSE streaming endpoint for global conversations.

    Identical contract to the client-scoped stream endpoint but operates on
    conversations with ``client_id IS NULL``.
    """
    _require_agents_configured()

    await _get_global_conversation_or_404(db, conversation_id, current_user.id)

    # model_spec is deprecated and ignored by the server (ticket 48).
    # The fallback chain in CHAT_FALLBACK_CHAIN is always used.

    service = ChatService()

    async def event_generator():
        async for event in service.stream(
            db=db,
            client_id=None,
            user=current_user,
            conversation_id=conversation_id,
            message=body.message,
            model_spec=None,
        ):
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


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
