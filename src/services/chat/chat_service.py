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
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import UUID

import structlog
from fleetmule_agents import MCPSessionStaleError
from fleetmule_agents.core.bundle import UserAgentBundle
from fleetmule_agents.core.deps import PlatformDeps
from pydantic_ai import (
    Agent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.chat import ChatConversation, ChatMessage
from src.db.models.client import Client, UserClientMembership
from src.db.models.user import User
from src.settings import get_settings

from .events import ChatEvent
from .prompts import WEB_CHAT_PROMPT_PREFIX
from .surface_tools import select_conversation_client

logger = structlog.get_logger(__name__)


async def _list_accessible_clients(
    db: AsyncSession, user: User
) -> list[tuple[int, str]]:
    """Return a list of ``(client_id, client_name)`` tuples this user can access.

    Admins see every client in the database; non-admins see only clients they
    have a ``UserClientMembership`` row for.  Returns an empty list if the
    user has access to zero clients.
    """
    if user.is_admin:
        result = await db.execute(select(Client.id, Client.name).order_by(Client.id))
    else:
        result = await db.execute(
            select(Client.id, Client.name)
            .join(
                UserClientMembership,
                UserClientMembership.client_id == Client.id,
            )
            .where(UserClientMembership.user_id == user.id)
            .order_by(Client.id)
        )
    return [(r.id, r.name) for r in result.all()]


def _format_clients_preamble(rows: list[tuple[int, str]]) -> str:
    """Format a list of ``(client_id, client_name)`` rows as a system preamble.

    Returns an empty string when *rows* is empty — callers should skip
    prepending in that case.
    """
    if not rows:
        return ""
    listing = ", ".join(f"id={cid} ({name})" for cid, name in rows)
    return (
        f"[Context — accessible clients for this user: {listing}]\n\n"
        "If a tenant-scoped action is requested and no client is bound yet, "
        "present the accessible clients above as a plain numbered list and "
        "ask one concise question. Do NOT give the user instructions on how "
        "to reply (no 'reply with the ID', no example phrasings). Parse any "
        "natural reply — numeric id, full name, partial name, ordinal, or "
        "fuzzy match — infer the intended client, and call "
        "`select_conversation_client` before proceeding.\n\n"
    )


async def _build_user_clients_preamble(db: AsyncSession, user: User) -> str:
    """Return a system-context preamble listing the clients this user can access.

    The global web chat endpoint passes ``client_id=None`` to ``ChatService`` —
    there is no tenant scope bound to the conversation — so without this
    preamble the orchestrator has no way to know which ``client_id`` to pass
    when it calls client-scoped MCP tools (e.g. ``list_drivers_api_v1_clients``).
    The LLM then tends to hallucinate ``client_id=1``, which 404s in any
    environment where that id happens not to exist, and the chat stream stalls.

    Admins see every client in the database; non-admins see only clients they
    have a ``UserClientMembership`` row for. Returns an empty string if the
    user has access to zero clients — in that case the LLM should ask the
    user or call ``list_clients_api_v1_clients`` itself, and we let the
    natural error path handle it.

    .. note::
        This function is retained as a thin wrapper around
        :func:`_list_accessible_clients` and :func:`_format_clients_preamble`
        for backwards compatibility with existing callers and tests.
    """
    rows = await _list_accessible_clients(db, user)
    return _format_clients_preamble(rows)


def _build_pydantic_model(spec: str) -> Model:
    """Build a pydantic-ai ``Model`` instance from a provider-prefixed spec string.

    .. deprecated::
        This function is no longer called by ``ChatService._run()``.  The web
        chat surface now always uses the multi-leg ``FallbackModel`` returned
        by ``src.services.chat.model_chain.get_chat_model_chain()`` (ticket 48).
        This function is kept for reversibility and is still exercised by
        ``tests/unit/test_chat_model_builder.py``.

    Uses the ``fleetmule_agents`` model factory so that API keys are sourced
    from ``AgentsConfig`` (not environment variable auto-loading) and provider
    construction is consistent with the rest of the agent layer.

    Thinking budgets are read from ``AgentsConfig`` so that models which require
    thinking mode (e.g. ``gemini-2.5-pro``) receive a valid non-zero budget
    instead of the hardcoded 0 that previously caused a 400 from the Google API.

    Args:
        spec: A ``"provider:model_name"`` string, e.g.
              ``"google-gla:gemini-2.5-flash"`` or
              ``"anthropic:claude-sonnet-4-5"``.

    Returns:
        A ``pydantic_ai.models.Model`` instance suitable for passing as
        ``model=`` to ``agent.iter()``.

    Raises:
        ValueError: The spec is malformed or uses an unknown provider prefix.
        ModelFactoryError: The required API key for the provider is not set.
    """
    from fleetmule_agents.core.config import _current_config  # noqa: PLC0415
    from fleetmule_agents.core.model_factory import _build_single_model  # noqa: PLC0415

    cfg = _current_config()
    # User-selected spec maps onto the orchestrator profile so that
    # thinking-budget application matches the primary chat model path.
    # v0.2.0 model_factory renamed _build_from_spec -> _build_single_model
    # and now requires a profile argument.
    return _build_single_model(cfg, "orchestrator", spec)


class ChatService:
    """Streaming chat service for the web AI assistant."""

    async def stream(
        self,
        db: AsyncSession,
        client_id: int | None,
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

        ── Why a producer/consumer queue? ───────────────────────────────
        ``_run`` opens nested ``async with`` blocks (UserAgentBundle,
        ``orchestrator.iter()``, ``node.stream(...)``).  pydantic-ai /
        anyio implement those as cancel scopes that MUST be aentered and
        aexited from the SAME asyncio task.  When this generator is
        consumed by Starlette's ``StreamingResponse``, the disconnect
        path closes the generator from a different task than the one
        that started it — anyio detects the cross-task aexit and raises::

            RuntimeError: Attempted to exit cancel scope in a different
                          task than it was entered in

        Wrapping the producer in a dedicated ``asyncio.Task`` keeps every
        ``async with`` open AND closed inside that single task.  We
        bridge events to the HTTP-side generator via an ``asyncio.Queue``
        and a sentinel.  On consumer-side cancellation we cancel the
        producer task and ``await`` it so its cleanup happens in its
        own task — exactly where it was entered.
        """
        # model_spec is kept on the signature for back-compat but is ignored
        # by the server (ticket 48). All requests use the fallback chain
        # configured in CHAT_FALLBACK_CHAIN.
        _ = model_spec

        # Sentinel object signalling end-of-stream from the producer.
        # ``None`` is fine here because ChatEvent is never None.
        queue: asyncio.Queue[ChatEvent | None] = asyncio.Queue()

        async def _producer() -> None:
            """Run ``_run`` to completion, pushing each event to the queue.

            Final ``put(None)`` always runs (even on cancellation /
            exception) via ``finally`` so the consumer never deadlocks
            waiting on an empty queue.  We deliberately do NOT have an
            ``except CancelledError`` branch — letting the cancellation
            propagate after the ``finally`` runs is the correct behaviour
            and avoids any need to wrap the sentinel ``put`` in a
            cancellation-suppressing helper.
            """
            try:
                async for ev in self._run(
                    db=db,
                    client_id=client_id,
                    user=user,
                    conversation_id=conversation_id,
                    message=message,
                ):
                    await queue.put(ev)
            except Exception:
                # Any unhandled error here is already logged + reported
                # by ``_run``'s own try/except.  Drop the sentinel via
                # the finally so the consumer can complete iteration.
                logger.exception("chat_producer_unexpected_error")
            finally:
                # Always drain the consumer — even on cancellation.
                # ``put_nowait`` is synchronous and is safe to call from
                # a finally block during cancellation, where any further
                # ``await`` would otherwise re-raise CancelledError and
                # leave the consumer waiting on an empty queue forever.
                # The queue is unbounded so this never raises QueueFull.
                queue.put_nowait(None)

        producer_task = asyncio.create_task(
            _producer(), name=f"chat-producer-{conversation_id}"
        )

        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield ev
        finally:
            # Consumer is exiting (normal completion, GeneratorExit from
            # Starlette disconnect, or upstream exception).  Cancel the
            # producer if it's still running and await it so its async
            # context managers are aexited inside the producer task —
            # the same task that aentered them.  This is what avoids
            # the anyio cross-task cancel scope error.
            if not producer_task.done():
                producer_task.cancel()
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                # We've already logged inside _producer / _run; swallow
                # here because we're in a generator finally and any
                # raise would mask the consumer's own exit reason.
                pass

    async def _run(
        self,
        db: AsyncSession,
        client_id: int | None,
        user: User,
        conversation_id: UUID,
        message: str,
    ) -> AsyncIterator[ChatEvent]:
        """Inner implementation — separated so stream() can wrap cleanly."""
        from src.services.chat.model_chain import get_chat_model_chain  # noqa: PLC0415

        settings = get_settings()
        # Track whether the user message has been persisted so the error
        # path can write a tombstone assistant reply if needed (avoids a
        # dangling user turn in the conversation history).
        user_msg_persisted = False
        # Track bundle lifecycle so the outer except can emit targeted log events.
        # _bundle_constructed: set to True once UserAgentBundle(...) is created.
        # _bundle_ready:       set to True once bundle.__aenter__() completes.
        # Both are initialised before the outer try so the except block can always
        # reference them without risk of NameError.
        _bundle_constructed = False
        _bundle_ready = False
        # Narrow user.id once — every authenticated user has an int PK.
        if user.id is None:
            yield ChatEvent(
                type="error",
                data={"message": "Authentication required."},
            )
            return

        try:
            # ── 1. Load recent history ─────────────────────────────────
            history_msgs = await self._load_history(
                db, conversation_id, settings.CHAT_MAX_HISTORY_MESSAGES
            )

            # ── 1.5 Resolve effective client_id ───────────────────────
            # The route-level client_id takes precedence (client-scoped path).
            # For global conversations (client_id=None from the route), check
            # whether the user previously bound a tenant via
            # select_conversation_client — read it from the DB row so that
            # the binding survives across HTTP requests / page reloads.
            if client_id is not None:
                effective_client_id: int | None = client_id
            else:
                conv = await ChatConversation.find(db, conversation_id)
                effective_client_id = conv.client_id if conv else None

                # Auto-bind when a non-admin user has exactly ONE accessible
                # client and the conversation has no binding yet.  This avoids
                # the "which client?" prompt when there is only one option.
                # Admins are excluded because their client list is the full
                # tenant directory — a single row there is not a meaningful
                # "only option" signal for that particular user.
                if effective_client_id is None and not user.is_admin:
                    accessible = await _list_accessible_clients(db, user)
                    if len(accessible) == 1:
                        auto_client_id = accessible[0][0]
                        if conv is not None:
                            conv.client_id = auto_client_id
                            await conv.save(db)
                        effective_client_id = auto_client_id
                        logger.info(
                            "chat_auto_bound_single_client",
                            user_id=user.id,
                            conversation_id=str(conversation_id),
                            client_id=auto_client_id,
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

            # ── 3.5 Build accessible-clients preamble (global chat only)
            # When effective_client_id is None the orchestrator has no tenant
            # scope bound to the conversation — inject a system-context
            # preamble listing the ids this user can access so the LLM picks
            # a real one.  Once the conversation is bound (effective_client_id
            # is set, either from a prior turn or via auto-bind above) the
            # preamble is omitted and the binding context comes from
            # PlatformDeps / inject_client_context instead.
            #
            # Important: only the message passed to orchestrator.iter() is
            # augmented; the persisted ChatMessage.content (saved above) is
            # the raw user input, so history replay on subsequent turns will
            # not accumulate stacking preambles.
            if effective_client_id is None:
                clients_preamble = await _build_user_clients_preamble(db, user)
                iter_message = (
                    f"{clients_preamble}{message}" if clients_preamble else message
                )
            else:
                iter_message = message

            # ── 4. Build PlatformDeps ──────────────────────────────────
            platform_deps = PlatformDeps(
                external_user_id=str(user.id),
                api_base_url=f"http://localhost:{settings.API_PORT or 8000}",
                bot_api_key=settings.BOT_API_KEY,
                client_id=effective_client_id,
                progress_callback=None,
                metadata={"surface": "web", "conversation_id": str(conversation_id)},
            )

            # ── 5. Stream via UserAgentBundle ─────────────────────────
            # In-process transport: UserAgentBundle constructs an
            # InProcessMCPTransport that calls FastMCP tools directly,
            # injecting `user` and `db` into the FastAPI dependency-override
            # layer.  No loopback HTTP connection is opened.
            #
            # select_conversation_client is a web-surface tool that persists
            # a tenant selection on a global conversation so that subsequent
            # turns carry the bound client_id automatically.
            bundle = UserAgentBundle(
                external_user_id=str(user.id),
                surface_tools=[select_conversation_client],
                surface="web",
                system_prompt_prefix=WEB_CHAT_PROMPT_PREFIX,
                user=user,
                db=db,
            )
            _bundle_constructed = True

            # Model picker is hidden — always use the fleetmule-api chat fallback
            # chain. model_spec is kept on the request body for schema back-compat
            # but is intentionally ignored here (see ticket 48).
            run_model = get_chat_model_chain()

            # Log at run start so operators can see which chain is being used.
            chain_legs = getattr(run_model, "models", [run_model])
            leg_names = [getattr(m, "model_name", str(m)) for m in chain_legs]
            logger.info(
                "chat_run_started",
                conversation_id=str(conversation_id),
                chain_legs=leg_names,
            )

            full_text_parts: list[str] = []
            assistant_msg: ChatMessage | None = None

            async with bundle as b:
                _bundle_ready = True
                try:
                    iter_kwargs: dict = {
                        "deps": platform_deps,
                        "message_history": pydantic_history,
                        "model": run_model,
                    }

                    async with b.orchestrator.iter(
                        iter_message,
                        **iter_kwargs,
                    ) as run:
                        async for node in run:
                            if Agent.is_model_request_node(node):
                                # Stream tokens from the LLM as they arrive
                                async with node.stream(run.ctx) as request_stream:
                                    async for event in request_stream:
                                        if isinstance(event, PartStartEvent):
                                            part = event.part
                                            if isinstance(part, TextPart):
                                                if part.content:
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
                                        elif isinstance(event, PartDeltaEvent):
                                            if isinstance(event.delta, TextPartDelta):
                                                chunk = event.delta.content_delta
                                                if chunk:
                                                    full_text_parts.append(chunk)
                                                    yield ChatEvent(
                                                        type="delta",
                                                        data={"text": chunk},
                                                    )
                                            # ToolCallPartDelta args streaming
                                            # is intentionally ignored — we
                                            # already emitted tool_call on
                                            # PartStartEvent and the frontend
                                            # does not render incremental args.
                            elif Agent.is_call_tools_node(node):
                                async with node.stream(run.ctx) as tool_stream:
                                    async for event in tool_stream:
                                        if isinstance(event, FunctionToolResultEvent):
                                            yield ChatEvent(
                                                type="tool_result",
                                                data={
                                                    "name": event.result.tool_name,
                                                    "result": str(event.result.content),
                                                },
                                            )

                        # ── 7. Persist assistant message ───────────
                        # pydantic-ai's AgentRunResult exposes usage() as a
                        # callable method (NOT an attribute) and the Usage
                        # object uses ``input_tokens`` / ``output_tokens``
                        # field names (NOT ``request_tokens`` / ``response_tokens``
                        # — those were the legacy 0.0.x names).  Reading the
                        # bound method object via getattr returns a non-None
                        # truthy callable, but it has no token attributes,
                        # so the previous code silently persisted None for
                        # every chat message.  The other agent paths
                        # (``agent_runner.py`` / ``application_agent``)
                        # already use the correct ``result.usage()`` form.
                        final_output = run.result
                        input_tokens: int | None = None
                        output_tokens: int | None = None
                        if final_output is not None:
                            try:
                                usage_obj = final_output.usage()
                                input_tokens = getattr(usage_obj, "input_tokens", None)
                                output_tokens = getattr(
                                    usage_obj, "output_tokens", None
                                )
                            except Exception:
                                logger.warning(
                                    "chat_usage_extract_failed",
                                    conversation_id=str(conversation_id),
                                    exc_info=True,
                                )
                        final_text = "".join(full_text_parts)
                        # Introspect the real answering leg from the run's
                        # message history.  pydantic-ai populates
                        # ``ModelResponse.model_name`` with the provider-
                        # reported model identifier.  We scan backwards for
                        # the last ``ModelResponse`` in the conversation so
                        # that tool-call round-trips don't confuse the pick.
                        # Fallback: first spec in CHAT_FALLBACK_CHAIN (best
                        # guess that avoids writing CHAT_DEFAULT_MODEL which
                        # may not match the chain at all — ticket 48).
                        persisted_model: str | None = None
                        try:
                            for msg in reversed(run.all_messages()):
                                if isinstance(msg, ModelResponse):
                                    persisted_model = msg.model_name or None
                                    if persisted_model:
                                        break
                        except Exception:
                            logger.warning(
                                "chat_model_name_extract_failed",
                                conversation_id=str(conversation_id),
                                exc_info=True,
                            )
                        if not persisted_model:
                            persisted_model = (
                                settings.CHAT_FALLBACK_CHAIN[0]
                                if settings.CHAT_FALLBACK_CHAIN
                                else settings.CHAT_DEFAULT_MODEL
                            )
                        assistant_msg = ChatMessage(
                            conversation_id=conversation_id,
                            role="assistant",
                            content=final_text,
                            model_spec=persisted_model,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                        )
                        await assistant_msg.save(db)

                        # Update conversation's last-used model
                        await self._update_conversation_model(
                            db, conversation_id, persisted_model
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
            #
            # Emit a targeted event when the bundle was constructed but
            # __aenter__() failed before the agent loop started.  This is the
            # most likely site for the 16:29 UTC production failures given the
            # ~53–80 ms response times (too fast for an LLM round-trip) and
            # the absence of new MCP session-ID logs in that window.
            #
            # Common __aenter__ failure modes on the inproc transport:
            #   RuntimeError — _build_mcp() called before configure(), or
            #                  mcp_server is None, or smoke_test_tags() found
            #                  an untagged MCP tool
            #   Exception    — build_orchestrator() or orchestrator.__aenter__()
            # These are separate from MCPSessionStaleError / UsageLimitExceeded
            # which are caught inside the bundle block by the inner handlers.
            if _bundle_constructed and not _bundle_ready:
                logger.error(
                    "chat_bundle_enter_failed",
                    user_id=user.id,
                    conversation_id=str(conversation_id),
                    exc_info=True,
                )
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
                        model_spec=None,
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
