"""ASGI middleware that auto-logs carrier-scoped mutations to the audit trail.

Intercepts successful (2xx) POST/PATCH/PUT/DELETE requests on carrier routes
(/api/v1/carriers, /api/v1/carriers/{client_id} and everything nested under it)
and writes an AuditLog entry in a fire-and-forget background task.  Zero code
changes needed in endpoints.  Routes outside /api/v1/carriers (the admin
console, /users) are not seen here and must call ``audit_service.record``
themselves.

Placement in middleware chain: after AccessLogMiddleware (needs structlog
contextvars to be bound by auth), before CORS.
"""

from __future__ import annotations

import asyncio
import json
import re

import structlog
from fleetmule_core.models.document import normalize_entity_type
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger(__name__)

MUTATION_METHODS: frozenset[str] = frozenset({"POST", "PATCH", "PUT", "DELETE"})
CARRIER_ROUTE_RE = re.compile(r"^/api/v1/carriers/(\d+)/(.+)$")
# The carrier itself: create, and edit or delete by id. No sub-path, so
# CARRIER_ROUTE_RE never matched them and they left no entry.
CARRIER_ROOT_RE = re.compile(r"^/api/v1/carriers(?:/(\d+))?/?$")

_SPECIAL_ACTIONS: list[tuple[re.Pattern[str], str, str]] = [
    # (pattern matching the REST path after /carriers/{id}/, action_string, target_type)
    (re.compile(r"^drivers/(\d+)/terminate$"), "driver.terminated", "driver"),
    (re.compile(r"^drivers/(\d+)/restore$"), "driver.restored", "driver"),
    (re.compile(r"^drivers/(\d+)/reactivate$"), "driver.reactivated", "driver"),
    (re.compile(r"^vehicles/(\d+)/archive$"), "vehicle.archived", "vehicle"),
    (re.compile(r"^vehicles/(\d+)/restore$"), "vehicle.restored", "vehicle"),
    # A candidate is a driver (ENG-947): the action keeps the route's name, the
    # target is the drivers row.
    (re.compile(r"^candidates/(\d+)/advance$"), "candidate.advanced", "driver"),
    (re.compile(r"^candidates/(\d+)/reject$"), "candidate.rejected", "driver"),
    (
        re.compile(r"^scheduled-tasks/(\d+)/pause$"),
        "scheduled_task.paused",
        "scheduled_task",
    ),
    (
        re.compile(r"^scheduled-tasks/(\d+)/resume$"),
        "scheduled_task.resumed",
        "scheduled_task",
    ),
    # Read generically these were "role.created" (indistinguishable from a
    # custom role being created) and "<role_name>.deleted". The role name is
    # in the path, which the entry's metadata keeps.
    (re.compile(r"^members/(\d+)/roles$"), "member.role_assigned", "user"),
    (re.compile(r"^members/(\d+)/roles/[^/]+$"), "member.role_revoked", "user"),
]

_SKIP_SUFFIXES = frozenset(
    {
        "/search",
        "/presign",
        "/scan-cdl",
        "/scan-registration",
        "/generate",
        "/vin-decode",
    }
)

_LABEL_FIELDS = ("name", "title", "unit_number", "document_type")


def _extract_from_response(body_bytes: bytes) -> tuple[str | None, str | None]:
    """Return (target_id, target_label) from a JSON response body.

    Returns (None, None) if parsing fails or no useful fields found.
    """
    try:
        data = json.loads(body_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None

    raw_id = data.get("id")
    target_id = str(raw_id) if raw_id is not None else None

    # Try first_name + last_name (Driver/Candidate)
    first = data.get("first_name")
    last = data.get("last_name")
    if first or last:
        label = f"{first or ''} {last or ''}".strip()
        return target_id, label or None

    # Try single-field labels in priority order
    for field in _LABEL_FIELDS:
        val = data.get(field)
        if val and isinstance(val, str):
            return target_id, val

    return target_id, None


def _should_skip(rest_path: str) -> bool:
    """Return True if this path is a non-mutation POST that shouldn't be audited."""
    for suffix in _SKIP_SUFFIXES:
        if rest_path.endswith(suffix):
            return True
    return False


def _match_carrier_route(path: str) -> tuple[str | None, str] | None:
    """Return (carrier_id, rest_path) for a carrier route, else None.

    ``rest_path`` is empty for the carrier itself; ``carrier_id`` is None only
    for the collection (``POST /api/v1/carriers``).
    """
    m = CARRIER_ROUTE_RE.match(path)
    if m:
        return m.group(1), m.group(2)
    m = CARRIER_ROOT_RE.match(path)
    if m:
        return m.group(1), ""
    return None


def _infer_carrier_action(
    method: str, carrier_id: str | None
) -> tuple[str, str, str | None] | None:
    """Derive (action, target_type, target_id) for a write to the carrier itself."""
    if carrier_id is None:
        return ("carrier.created", "carrier", None) if method == "POST" else None
    verb = {"PATCH": "updated", "PUT": "updated", "DELETE": "deleted"}.get(method)
    return (f"carrier.{verb}", "carrier", carrier_id) if verb else None


def _infer_action(method: str, rest_path: str) -> tuple[str, str, str | None] | None:
    """Derive (action, target_type, target_id) from HTTP method + URL path.

    Returns None if the route should not be audited.
    """
    # 1. Check special actions first
    for pattern, action, target_type in _SPECIAL_ACTIONS:
        m = pattern.match(rest_path)
        if m:
            target_id = m.group(1) if m.lastindex else None
            return (action, target_type, target_id)

    # 2. Generic fallback: parse URL segments
    segments = [s for s in rest_path.split("/") if s]
    if not segments:
        return None

    # Find the deepest resource/id pair
    # e.g. "vehicles/7/pm-schedules/3" → target_type="pm_schedule", target_id="3"
    # e.g. "drivers" (POST) → target_type="driver", target_id=None
    resource = None
    target_id = None

    # Walk from end to find the last resource segment
    for i in range(len(segments) - 1, -1, -1):
        if segments[i].isdigit():
            target_id = segments[i]
            if i > 0 and not segments[i - 1].isdigit():
                resource = segments[i - 1]
                break
        else:
            resource = segments[i]
            break

    if not resource:
        return None

    # Singularize and normalize
    target_type = (
        resource.rstrip("s")
        if resource.endswith("s") and not resource.endswith("ss")
        else resource
    )
    target_type = target_type.replace("-", "_")

    # Method → verb
    VERB_MAP = {
        "POST": "created",
        "PATCH": "updated",
        "PUT": "updated",
        "DELETE": "deleted",
    }
    verb = VERB_MAP.get(method, "modified")

    action = f"{target_type}.{verb}"
    # ``candidates/7`` updates the drivers row 7: the action keeps the route's
    # name and the target is filed as a driver (ENG-947).
    return (action, normalize_entity_type(target_type), target_id)


# Background tasks are stored in this set to prevent garbage-collection
# before completion.  Each task removes itself via a done-callback.
_background_tasks: set[asyncio.Task] = set()  # type: ignore[type-arg]


async def _write_audit_entry(
    *,
    client_id: int | None,
    actor_user_id: int | None,
    actor_name: str,
    action: str,
    target_type: str,
    target_id: str | None,
    target_label: str | None,
    request_id: str | None,
    method: str,
    path: str,
) -> None:
    """Write an audit log entry using a standalone DB session.

    Constructs AuditLog directly rather than calling audit_service.record()
    because this runs in a fire-and-forget background task with its own
    session and no User object — the actor is represented by the email
    string from structlog contextvars.  Commits immediately and independently
    of the request session.
    """
    try:
        from fleetmule_core.db.session import async_session_factory  # noqa: PLC0415
        from fleetmule_core.models.audit_log import AuditLog  # noqa: PLC0415

        async with async_session_factory() as db:
            metadata = {
                "source": "middleware",
                "request_id": request_id,
                "method": method,
                "path": path,
            }
            if target_label:
                metadata["target_label"] = target_label
            entry = AuditLog(
                client_id=client_id,
                actor_user_id=actor_user_id,
                actor_name=actor_name,
                action=action,
                target_type=target_type,
                target_id=str(target_id) if target_id is not None else None,
                metadata_=metadata,
            )
            db.add(entry)
            await db.commit()
    except Exception:
        logger.warning("audit_write_failed", action=action, exc_info=True)


class AuditMiddleware:
    """Fire-and-forget audit logging for carrier-scoped mutation endpoints.

    Intercepts successful (2xx) POST/PATCH/PUT/DELETE requests on
    /api/v1/carriers, /api/v1/carriers/{client_id} and the routes nested under
    it, and writes an AuditLog entry as a background task.  No endpoint code
    changes required.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "")
        path = scope.get("path", "")

        # Quick exit for non-mutations and non-carrier routes
        if method not in MUTATION_METHODS:
            await self.app(scope, receive, send)
            return

        carrier_route = _match_carrier_route(path)
        if carrier_route is None:
            await self.app(scope, receive, send)
            return

        carrier_id, rest_path = carrier_route

        # Skip non-mutation POSTs
        if rest_path and _should_skip(rest_path):
            await self.app(scope, receive, send)
            return

        # Capture response status and body
        status_code = 500
        response_body_parts: list[bytes] = []

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    response_body_parts.append(chunk)
            await send(message)

        await self.app(scope, receive, send_wrapper)

        # Only audit successful mutations
        if not (200 <= status_code < 300):
            return

        # Read user context from structlog contextvars (bound by auth dep)
        ctx = structlog.contextvars.get_contextvars()

        # If a service-level audit was already written during this request,
        # skip the middleware's generic fallback to avoid duplicate entries.
        if ctx.get("_audit_recorded"):
            return

        # Infer the action
        if rest_path:
            result = _infer_action(method, rest_path)
        else:
            result = _infer_carrier_action(method, carrier_id)
        if result is None:
            return

        action, target_type, target_id = result

        # Extract label + resolved target_id from response body
        response_body = b"".join(response_body_parts)
        response_id, target_label = _extract_from_response(response_body)

        # For POST creates, URL has no target_id — use the one from response
        if target_id is None and response_id is not None:
            target_id = response_id

        # A new carrier's id exists only in the response.
        if carrier_id is None and target_type == "carrier":
            carrier_id = target_id
        client_id = int(carrier_id) if carrier_id and carrier_id.isdigit() else None

        raw_uid = ctx.get("user_id")
        user_id = int(raw_uid) if isinstance(raw_uid, int) else None
        user_email = ctx.get("user_email")
        request_id = ctx.get("request_id")

        # Fire-and-forget background write (stored in _background_tasks to
        # prevent garbage-collection before completion)
        task = asyncio.create_task(
            _write_audit_entry(
                client_id=client_id,
                actor_user_id=user_id,
                actor_name=str(user_email) if user_email else "system",
                action=action,
                target_type=target_type,
                target_id=target_id,
                target_label=target_label,
                request_id=request_id,
                method=method,
                path=path,
            )
        )
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
