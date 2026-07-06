"""Fire-and-forget MCP usage tracking (issue #308).

Records one row per resolved tool call or non-2xx MCP response into
``mcp_tool_usage`` — mirroring the ``AuditMiddleware._write_audit_entry``
pattern: ``asyncio.create_task`` with a strong-ref set to prevent GC, and
any exception during the write is swallowed with a warning.  Successful
protocol chatter (``initialize``, ``tools/list``, keepalives) is not
persisted — those live in structured logs only.

Identity trust: rows written by the in-band ``ToolCallLoggingMiddleware``
carry verified ``user_id``.  Rows written by the outer
``MCPUsageTrackingMiddleware`` never populate ``user_id`` — an attacker
could forge a JWT and pollute a specific user's stats.  Peeked values from
the outer layer live in ``metadata_["unverified_*"]`` for debugging.

For OAuth (Claude Desktop) callers the JWT ``sub`` is a Google opaque id;
``user_id`` stays NULL and the verified email lives in
``metadata_["email"]`` on in-band success rows.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal, get_args

import structlog

from src.mcp._identity import MCP_REJECT_REASON_ORIGIN

logger = structlog.get_logger(__name__)


Outcome = Literal[
    "success",
    "tool_error",
    "auth_error",
    "forbidden",
    "rate_limited",
    "origin_rejected",
    "not_found",
    "unknown",
]

CallerType = Literal["user", "bot", "anonymous"]

# ``off``       — no rows written, no structured log emitted.
# ``log_only``  — emit ``mcp.usage`` structlog line, skip DB write.
#                 Useful during rollout or as an emergency fallback when
#                 the ``mcp_tool_usage`` table is unavailable.
# ``enforce``   — log + fire-and-forget DB write.
Mode = Literal["off", "log_only", "enforce"]

_MODES: frozenset[str] = frozenset(get_args(Mode))

# Postgres ``INTEGER`` upper bound.  ``users.id`` is ``sa.Integer`` (INT32);
# a ``sub`` claim larger than this cannot be a bot-minted users.id and would
# fail INSERT — the row would then be silently dropped by ``_persist``.
_INT32_MAX = 2**31 - 1


# Strong-refs prevent GC of in-flight background writes; each task removes
# itself via ``add_done_callback``.  Mirrors ``AuditMiddleware``.
_background_tasks: set[asyncio.Task[None]] = set()


def outcome_from_status(status_code: int, reject_reason: str | None) -> Outcome:
    """Map an HTTP status (+ inner-middleware reject reason) to an outcome.

    Finer detail than the coarse ``Outcome`` value is preserved in
    ``metadata_["reject_reason"]``.
    """
    if status_code == 401:
        return "auth_error"
    if status_code == 403:
        if reject_reason == MCP_REJECT_REASON_ORIGIN:
            return "origin_rejected"
        return "forbidden"
    if status_code == 404:
        return "not_found"
    if status_code == 429:
        return "rate_limited"
    if 200 <= status_code < 300:
        return "success"
    return "unknown"


async def _persist(payload: dict[str, Any]) -> None:
    try:
        from fleetmule_core.db.session import async_session_factory  # noqa: PLC0415
        from fleetmule_core.models.mcp_tool_usage import MCPToolUsage  # noqa: PLC0415

        async with async_session_factory() as db:
            db.add(MCPToolUsage(**payload))
            await db.commit()
    except Exception:
        # Enough context to grep the failing row's shape without leaking any
        # metadata_ payload (email / unverified_sub) into ops logs.
        logger.warning(
            "mcp_usage_write_failed",
            outcome=payload.get("outcome"),
            tool_name=payload.get("tool_name"),
            caller_type=payload.get("caller_type"),
            user_id=payload.get("user_id"),
            http_status=payload.get("http_status"),
            exc_info=True,
        )


def record_usage(
    *,
    mode: Mode = "log_only",
    user_id: int | None = None,
    caller_type: CallerType,
    surface: str | None = None,
    iss: str | None = None,
    tool_name: str | None = None,
    outcome: Outcome,
    http_status: int | None = None,
    ip: str | None = None,
    origin: str | None = None,
    duration_ms: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Emit a structured log line and (in ``enforce`` mode) enqueue a DB write.

    Raises ``ValueError`` on unknown ``mode`` — guards against env-var
    typos that would otherwise silently fall through.
    """
    if mode not in _MODES:
        raise ValueError(f"invalid MCP_USAGE_TRACKING mode: {mode!r}")
    if mode == "off":
        return

    payload: dict[str, Any] = {
        "user_id": user_id,
        "caller_type": caller_type,
        "surface": surface,
        "iss": iss,
        "tool_name": tool_name,
        "outcome": outcome,
        "http_status": http_status,
        "ip": ip,
        "origin": origin,
        "duration_ms": duration_ms,
        "metadata_": metadata,
    }

    logger.info(
        "mcp.usage",
        tool_name=tool_name,
        outcome=outcome,
        http_status=http_status,
        user_id=user_id,
        caller_type=caller_type,
        surface=surface,
        iss=iss,
        duration_ms=duration_ms,
        mode=mode,
    )

    if mode == "log_only":
        return

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        logger.warning("mcp_usage_enqueue_outside_loop", outcome=outcome)
        return

    task = asyncio.create_task(_persist(payload))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def caller_type_from_surface(surface: str | None) -> CallerType:
    """Derive ``caller_type`` from a *verified* JWT ``surface`` claim.

    Never returns ``"anonymous"`` — that value is written directly by the
    HTTP-layer middleware for requests that never crossed the auth
    boundary, where the surface claim cannot be trusted.
    """
    return "user" if surface is None else "bot"


def parse_user_id(value: Any) -> int | None:
    """Coerce a JWT ``sub`` to ``users.id``; ``None`` for opaque Google subs.

    Google OAuth subs are all-numeric strings (e.g. ``115823905432107896543``)
    but far exceed INT32 range and cannot be a real ``users.id``.  Returning
    a value outside the ``[1, INT32_MAX]`` band would fail INSERT and drop
    the row silently — clamp to ``None`` so the caller writes NULL instead.
    """
    if value is None:
        return None
    if isinstance(value, bool):  # bool is a subclass of int — reject.
        return None
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError:
            return None
    else:
        return None
    return parsed if 0 < parsed <= _INT32_MAX else None
