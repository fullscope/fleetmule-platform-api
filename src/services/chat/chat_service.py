"""ChatService — orchestrates the AI chat loop for the web surface.

Responsibilities:
  1. Load conversation history from DB.
  2. Persist incoming user message.
  3. Build a UserAgentBundle for the requesting user (new bundle per request —
     web chat is stateless between HTTP requests unlike the long-lived Telegram
     dispatcher; the MCP connection lifecycle is scoped to a single streaming
     response).
  4. Drive the orchestrator's .iter() loop, translating pydantic-ai stream
     events into ChatEvent objects for SSE delivery.
  5. Persist the completed assistant message + usage on success.
  6. Catch all errors and yield an "error" ChatEvent — never let exceptions
     leak after streaming has begun (the HTTP response is already in flight).

Per-request model override:
  If ``model_spec`` is provided and it's in APP_CHAT_ALLOWED_MODELS, we
  temporarily inject it into the AgentsConfig's ``user_model_overrides`` dict
  using the user's stable int key.  This is the simplest approach that re-uses
  the existing per-user override mechanism in the agents package without
  requiring API changes.  The key is derived as::

      user_int_key = user.id  # users.id is already an int in this codebase

  After the run completes (or errors), the override is removed so it does not
  bleed into unrelated requests.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

import structlog
from fleetmule_agents import MCPSessionStaleError, _current_config
from fleetmule_agents.core.bundle import UserAgentBundle
from fleetmule_agents.core.deps import PlatformDeps
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.chat import ChatConversation, ChatMessage
from src.db.models.user import User
from src.settings import get_settings

from .events import ChatEvent

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def _temporary_model_override(user_id: int, model_spec: str):
    """Context manager that temporarily installs a per-user model override.

    Mutates ``AgentsConfig.user_model_overrides[user_id] = model_spec`` for
    the duration of the context, then restores the previous value (or removes
    the key if it wasn't present before).  Thread/task-safe only within a
    single asyncio event loop — concurrent requests for the same user_id could
    race, but this is acceptable: the last writer wins and in practice users do
    not submit two simultaneous chat requests.
    """
    cfg = _current_config()
    previous = cfg.user_model_overrides.get(user_id)
    cfg.user_model_overrides[user_id] = model_spec
    try:
        yield
    finally:
        if previous is None:
            cfg.user_model_overrides.pop(user_id, None)
        else:
            cfg.user_model_overrides[user_id] = previous


class ChatService:
    """Streaming chat service for the web AI assistant."""

    async def stream(
        self,
        db: AsyncSession,
        client_id: int,
        user: User,
        conversation_id: UUID,
        message: str,
        model_spec: str | None,
    ) -> AsyncIterator[ChatEvent]:
        """Stream chat events for a single user turn.

        Yields ChatEvent objects suitable for SSE serialisation.  All
        exceptions are caught and converted to an ``error`` event — the caller
        MUST NOT propagate exceptions after the generator has been iterated
        once (the HTTP response is already streaming).
        """
        settings = get_settings()

        # Validate model_spec against the allowed list
        effective_model: str | None = None
        if model_spec and model_spec in settings.CHAT_ALLOWED_MODELS:
            effective_model = model_spec

        async for event in self._run(
            db=db,
            client_id=client_id,
            user=user,
            conversation_id=conversation_id,
            message=message,
            effective_model=effective_model,
        ):
            yield event

    async def _run(
        self,
        db: AsyncSession,
        client_id: int,
        user: User,
        conversation_id: UUID,
        message: str,
        effective_model: str | None,
    ) -> AsyncIterator[ChatEvent]:
        """Inner implementation — separated so stream() can wrap cleanly."""
        settings = get_settings()
        # Track whether the user message has been persisted so the error
        # path can write a tombstone assistant reply if needed (avoids a
        # dangling user turn in the conversation history).
        user_msg_persisted = False
        # Narrow user.id once — every authenticated user has an int PK.
        if user.id is None:
            yield ChatEvent(
                type="error",
                data={"message": "Authentication required."},
            )
            return
        user_id_int: int = user.id

        try:
            # ── 1. Load recent history ─────────────────────────────────
            history_msgs = await self._load_history(
                db, conversation_id, settings.CHAT_MAX_HISTORY_MESSAGES
            )

            # ── 2. Persist user message ────────────────────────────────
            user_msg = ChatMessage(
                conversation_id=conversation_id,
                role="user",
                content=message,
            )
            await user_msg.save(db)
            user_msg_persisted = True

            # ── 3. Build pydantic-ai message history ───────────────────
            pydantic_history = _build_pydantic_history(history_msgs)

            # ── 4. Build PlatformDeps ──────────────────────────────────
            platform_deps = PlatformDeps(
                external_user_id=str(user.id),
                api_base_url=f"http://localhost:{settings.API_PORT or 8000}",
                bot_api_key=settings.BOT_API_KEY,
                client_id=client_id,
                progress_callback=None,
                metadata={"surface": "web", "conversation_id": str(conversation_id)},
            )

            # ── 5. Stream via UserAgentBundle ─────────────────────────
            # UserAgentBundle._build_mcp() reads mcp_server_url + bot_api_key
            # from AgentsConfig (set at startup by _configure_agents()).
            # The bundle uses "X-Telegram-User-Id" header for the legacy bot
            # path; for web users we pass str(user.id) — the MCP server
            # recognises it via get_current_user() using the JWT on the HTTP
            # request, so the header here is informational only.
            # user.id is already an int PK — use it directly as the bundle key.
            bundle = UserAgentBundle(
                external_user_id=str(user.id),
                surface_tools=None,
                surface="web",
            )

            full_text_parts: list[str] = []
            assistant_msg: ChatMessage | None = None

            override_ctx = (
                _temporary_model_override(user_id_int, effective_model)
                if effective_model
                else _noop_context()
            )

            async with override_ctx:
                async with bundle as b:
                    try:
                        async with b.orchestrator.iter(
                            message,
                            deps=platform_deps,
                            message_history=pydantic_history,
                        ) as run:
                            async for node in run:
                                if hasattr(node, "model_response"):
                                    # ModelResponse node — contains parts
                                    for part in node.model_response.parts:
                                        if isinstance(part, TextPart):
                                            full_text_parts.append(part.content)
                                            yield ChatEvent(
                                                type="delta",
                                                data={"text": part.content},
                                            )
                                        elif isinstance(part, ToolCallPart):
                                            args_repr = (
                                                part.args
                                                if isinstance(part.args, str)
                                                else json.dumps(part.args)
                                            )
                                            yield ChatEvent(
                                                type="tool_call",
                                                data={
                                                    "name": part.tool_name,
                                                    "args": args_repr,
                                                },
                                            )
                                elif hasattr(node, "tool_responses"):
                                    for tr in node.tool_responses:
                                        if isinstance(tr, ToolReturnPart):
                                            yield ChatEvent(
                                                type="tool_result",
                                                data={
                                                    "name": tr.tool_name,
                                                    "result": str(tr.content),
                                                },
                                            )

                            # ── 7. Persist assistant message ───────────
                            final_output = run.result
                            usage = getattr(final_output, "usage", None)
                            input_tokens = (
                                getattr(usage, "request_tokens", None)
                                if usage
                                else None
                            )
                            output_tokens = (
                                getattr(usage, "response_tokens", None)
                                if usage
                                else None
                            )
                            final_text = "".join(full_text_parts)
                            assistant_msg = ChatMessage(
                                conversation_id=conversation_id,
                                role="assistant",
                                content=final_text,
                                model_spec=effective_model,
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                            )
                            await assistant_msg.save(db)

                            # Update conversation's last-used model
                            await self._update_conversation_model(
                                db, conversation_id, effective_model
                            )

                            yield ChatEvent(
                                type="done",
                                data={
                                    "message_id": str(assistant_msg.id),
                                    "usage": {
                                        "input_tokens": input_tokens,
                                        "output_tokens": output_tokens,
                                    },
                                },
                            )

                    except MCPSessionStaleError:
                        logger.warning(
                            "chat_mcp_session_stale",
                            user_id=user.id,
                            conversation_id=str(conversation_id),
                        )
                        yield ChatEvent(
                            type="error",
                            data={
                                "message": (
                                    "The AI connection was reset. "
                                    "Please resend your message."
                                )
                            },
                        )

                    except UsageLimitExceeded:
                        logger.warning(
                            "chat_usage_limit_exceeded",
                            user_id=user.id,
                        )
                        yield ChatEvent(
                            type="error",
                            data={
                                "message": (
                                    "Usage limit reached for this session. "
                                    "Please start a new conversation."
                                )
                            },
                        )

        except Exception:
            # Log the full traceback server-side; never leak exception
            # detail to the client (raw str(exc) on a SQLAlchemy /
            # pydantic-ai error can disclose query text, table names,
            # API URLs, or auth header names).
            logger.error(
                "chat_stream_error",
                user_id=user.id,
                conversation_id=str(conversation_id),
                exc_info=True,
            )
            # Best-effort tombstone so the conversation history is not
            # left with a dangling user turn after a failure.
            if user_msg_persisted:
                try:
                    failed_msg = ChatMessage(
                        conversation_id=conversation_id,
                        role="assistant",
                        content="",
                        model_spec=effective_model,
                    )
                    await failed_msg.save(db)
                except Exception:
                    # Do not mask the original error path on cleanup
                    # failure — just log and proceed.
                    logger.warning(
                        "chat_tombstone_persist_failed",
                        conversation_id=str(conversation_id),
                        exc_info=True,
                    )
            yield ChatEvent(
                type="error",
                data={"message": ("An unexpected error occurred. Please try again.")},
            )

    # ── Helpers ────────────────────────────────────────────────────────────

    async def _load_history(
        self,
        db: AsyncSession,
        conversation_id: UUID,
        limit: int,
    ) -> list[ChatMessage]:
        """Return the most recent ``limit`` messages for the conversation."""
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conversation_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        result = await db.execute(stmt)
        msgs = list(result.scalars().all())
        # Return in chronological order (oldest first)
        msgs.reverse()
        return msgs

    async def _update_conversation_model(
        self,
        db: AsyncSession,
        conversation_id: UUID,
        model_spec: str | None,
    ) -> None:
        """Update the conversation's model_spec to reflect the last-used model."""
        if model_spec is None:
            return
        conv = await ChatConversation.find(db, conversation_id)
        if conv:
            conv.model_spec = model_spec
            await conv.save(db)


def _build_pydantic_history(messages: list[ChatMessage]) -> list:
    """Convert stored ChatMessage rows to pydantic-ai message objects.

    pydantic-ai accepts a list of ModelRequest / ModelResponse for history.
    We reconstruct from the stored role + content fields.
    """
    history = []
    for msg in messages:
        if msg.role == "user":
            history.append(ModelRequest(parts=[UserPromptPart(content=msg.content)]))
        elif msg.role == "assistant":
            history.append(ModelResponse(parts=[TextPart(content=msg.content)]))
        # Skip tool messages — they are internal orchestrator detail
    return history


@asynccontextmanager
async def _noop_context():
    """No-op async context manager used when no model override is needed."""
    yield
