"""Files for MCP clients that cannot send multipart.

``FastMCP.from_fastapi`` sends every tool call as a JSON body, so each
``UploadFile`` route on the agent surface — document upload, binder filing, CDL
scans, attachments — read no form fields at all and answered 422 to every
external MCP client (ENG-962). Molly is unaffected: she calls REST directly and
builds multipart from the surface's own file store.

Those tools now take a file argument a JSON caller can fill, in one of two
shapes:

- ``{"upload_id": ...}`` from :func:`create_upload_link`, a native tool that
  mints a single-use link on this API (``PUT /api/v1/public/uploads/{token}``,
  served by ``endpoints/public_uploads.py``). The client sends the bytes there
  from wherever the file is, so they never pass through the model.
- ``{"content_base64": ..., "filename": ...}`` inline, for a small file, so a
  client that cannot reach the link at all can still file one.

How it is wired (``src/main.py``):

- :class:`FileFieldSchema` replaces each octet-stream field in a multipart
  tool's schema with :data:`FILE_REF_SCHEMA`.
- :meth:`FileBridge.rewrite_multipart_request`, a request hook on the proxy's
  ``httpx`` client, resolves each reference and re-encodes the call as the
  multipart form the route expects, so the routes themselves are unchanged.
- :func:`release_consumed_uploads`, the matching response hook, deletes a
  staged upload once a call using it succeeds; a failed call leaves it for a
  retry with the same id.
- :func:`sweep_staged_uploads`, run hourly, deletes what nothing released.

A staged upload is a Redis record (keyed on a SHA-256 of the token, so a dump
of Redis is not a set of working links) plus an S3 object under
:data:`STAGING_PREFIX`. It is bound to the MCP principal that minted it: any
other caller resolving it is told what an unknown id is told.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import binascii
import copy
import email.policy
import hashlib
import json
import mimetypes
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.parser import BytesParser
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import httpx2
import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.transforms import GetToolNext, Transform
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastmcp import FastMCP
    from fastmcp.tools.base import Tool
    from fastmcp.utilities.versions import VersionSpec

logger = structlog.get_logger(__name__)

#: How long a link stays usable, from creation. Long enough for a client to
#: work through a folder of files one by one; short enough that a leaked link is
#: dead by the time anyone reads the log it leaked into.
UPLOAD_TTL_SECONDS = 60 * 60

#: Matches the largest cap on the routes these files feed (25 MB for binder,
#: dispute and document uploads). A route with a tighter cap still refuses on
#: its own, with its own message.
UPLOAD_MAX_BYTES = 25 * 1024 * 1024

#: Decoded size limit for ``content_base64``. The model writes the base64 out
#: token by token, so past a few hundred KB the call fails at the client long
#: before it reaches us; the limit says so in a message instead.
INLINE_MAX_BYTES = 256 * 1024

#: Total bytes one tool call may carry, across every file in it. The hook holds
#: a call's files in memory to re-encode them, and ``bulk_document_intake``
#: takes twenty — so the per-file cap above does not bound the call.
CALL_MAX_BYTES = 50 * 1024 * 1024

STAGING_PREFIX = "mcp-uploads/"

#: Hidden from MCP only — the REST routes and their tags are unchanged, so the
#: web app's upload flow and Molly are unaffected. The presigns answer with a
#: storage form that only a browser on our own origin can post, so to an MCP
#: client they are a dead end that also names the storage provider;
#: ``record_task_attachment`` accepts only a key one of them minted.
PRESIGN_FLOW_TOOLS = frozenset(
    {
        "generate_presigned_url",
        "presign_incident_attachment_upload",
        "presign_task_attachment",
        "record_task_attachment",
    }
)

UPLOAD_TOOL_NAME = "create_upload_link"

#: Tag on :data:`UPLOAD_TOOL_NAME`. Any ``agent:`` tag exposes it exactly when
#: the rest of the agent surface is exposed; nothing else reads this one.
UPLOAD_TOOL_TAG = "agent:files"

_RECORD_KEY = "mcp_upload:{digest}"
_CLAIM_KEY = "mcp_upload:{digest}:put"
_EXTENSION_KEY = "fleetmule_consumed_uploads"
_OCTET_STREAM = "application/octet-stream"
_MAX_FILENAME_CHARS = 255
_MEDIA_TYPE = re.compile(r"^[\w.+-]+/[\w.+-]+$")
_DATA_URL = re.compile(r"^data:([^;,]*)(?:;[^;,]*)*;base64,", re.IGNORECASE)

FILE_REF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "The file. Pass {upload_id} from create_upload_link (any size; upload "
        "the bytes to its upload_url first), or {content_base64, filename} for "
        f"a file up to {INLINE_MAX_BYTES // 1024} KB."
    ),
    "properties": {
        "upload_id": {
            "type": "string",
            "description": "From create_upload_link, once the bytes are uploaded.",
        },
        "content_base64": {
            "type": "string",
            "description": "The whole file, base64-encoded. Small files only.",
        },
        "filename": {
            "type": "string",
            "description": "Required with content_base64, e.g. 'cab-card.pdf'.",
        },
        "content_type": {
            "type": "string",
            "description": "MIME type, e.g. 'application/pdf'. Optional.",
        },
    },
}

#: What a caller is told when the staging store cannot be reached. Fixed wording
#: on purpose: FastMCP would otherwise relay the driver's own error, which names
#: the host it failed to connect to.
_UNAVAILABLE = "File uploads are temporarily unavailable. Try again shortly."

#: One message for every token that does not resolve — unknown, expired, or
#: already filed and released — so a guessed string learns nothing.
UNKNOWN_LINK = "This upload link is not valid or has expired. Ask for a new one."

#: A token that resolves has already told its holder it was real, so the PUT
#: route can say exactly why it is refusing.
ALREADY_UPLOADED = (
    "This link already holds a file. Pass its upload_id to the upload tool, or "
    "ask for a new link to upload a different file."
)
UPLOAD_IN_PROGRESS = "A file is already being uploaded to this link."


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def current_principal() -> str | None:
    """The verified MCP caller, or ``None`` outside an authenticated call.

    Mirrors how ``get_current_user`` resolves an MCP token (``src/api/deps.py``,
    Path 3): a bot token by ``surface`` + ``sub``, an OAuth token by email. The
    token in this context var is the one the auth backend verified, unlike the
    peeked claims in ``_identity``.
    """
    try:
        from fastmcp.server.dependencies import get_access_token  # noqa: PLC0415

        token = get_access_token()
    except Exception:
        return None
    claims = (token.claims if token else None) or {}
    sub, surface = claims.get("sub"), claims.get("surface")
    if sub and surface:
        return f"bot:{surface}:{sub}"
    email = claims.get("email")
    if isinstance(email, str) and email:
        return f"oauth:{email.lower()}"
    return None


# ---------------------------------------------------------------------------
# Argument hygiene
# ---------------------------------------------------------------------------


def _refuse(field: str, message: str) -> ToolError:
    return ToolError(f"{field}: {message}")


def _clean_filename(field: str, value: Any) -> str:
    """A bare file name: a path a client sends is cut to its last segment."""
    if not isinstance(value, str):
        raise _refuse(field, "filename must be a string, e.g. 'cab-card.pdf'.")
    name = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name:
        raise _refuse(field, "filename is empty.")
    if len(name) > _MAX_FILENAME_CHARS:
        raise _refuse(field, f"filename is over {_MAX_FILENAME_CHARS} characters.")
    return name


def _clean_content_type(field: str, value: Any) -> str | None:
    """The bare media type; parameters such as ``; charset=utf-8`` are dropped."""
    if value is None:
        return None
    media_type = value.split(";", 1)[0].strip() if isinstance(value, str) else ""
    if not _MEDIA_TYPE.match(media_type):
        raise _refuse(field, "content_type must be a MIME type like 'application/pdf'.")
    return media_type.lower()


def _content_type(*declared: str | None, filename: str) -> str:
    """The first type a caller declared, else a guess from the name.

    Never silently octet-stream when the name says more: the scan routes check
    the type, and a photo sent as ``application/octet-stream`` is refused.
    """
    for value in declared:
        if value:
            return value
    return mimetypes.guess_type(filename)[0] or _OCTET_STREAM


def _decode_inline(field: str, text: str) -> tuple[bytes, str | None]:
    """Bytes and any type a ``data:`` prefix declared.

    Lenient about how models and tools actually write base64 — a ``data:`` URL,
    line breaks (``base64`` wraps at 76 columns), the URL-safe alphabet,
    missing padding — and strict about anything else.
    """
    text = text.strip()
    declared = None
    if match := _DATA_URL.match(text):
        declared = match.group(1).strip().lower() or None
        text = text[match.end() :]
    payload = "".join(text.split()).replace("-", "+").replace("_", "/")
    payload += "=" * (-len(payload) % 4)
    try:
        return base64.b64decode(payload, validate=True), declared
    except (binascii.Error, ValueError):
        raise _refuse(field, "content_base64 is not valid base64.") from None


def _decoded_size(text: str) -> int:
    """Approximate decoded size, without decoding — for logs only."""
    if match := _DATA_URL.match(text.strip()):
        text = text.strip()[match.end() :]
    payload = "".join(text.split()).rstrip("=")
    return len(payload) * 3 // 4


# ---------------------------------------------------------------------------
# Staging store
# ---------------------------------------------------------------------------


class StagingUnavailable(RuntimeError):
    """The staging store is not configured in this deploy."""


#: Everything that means "the staging store cannot answer right now". Each
#: caller turns it into its own surface's refusal — a tool error or a 503.
STORE_ERRORS = (RedisError, StagingUnavailable)


def make_redis() -> Redis:
    """Fresh async Redis client. Caller must ``aclose()`` it."""
    url = get_settings().REDIS_URL
    if not url:
        raise StagingUnavailable("REDIS_URL is not set")
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


def _digest(upload_id: str) -> str:
    return hashlib.sha256(upload_id.encode()).hexdigest()


def _staging_key(digest: str) -> str:
    # Keyed on the digest too, so the object name is no more a credential than
    # the Redis key is.
    return f"{STAGING_PREFIX}{digest}"


def public_base_url(request_url: str | None = None) -> str:
    """Origin the link is built on: the API's public URL, else the origin of
    the request (local dev runs with ``MCP_BASE_URL`` unset).

    Only the origin is taken from the request: the MCP app is mounted under a
    path, and its base URL carries that path.
    """
    configured = get_settings().MCP_BASE_URL
    if configured:
        return configured.rstrip("/")
    if not request_url:
        return ""
    parts = urlsplit(request_url)
    return f"{parts.scheme}://{parts.netloc}" if parts.netloc else ""


async def create_upload(
    redis: Redis,
    *,
    principal: str,
    filename: str,
    content_type: str | None,
    base_url: str,
) -> dict[str, Any]:
    """Mint a single-use upload link bound to ``principal``."""
    upload_id = secrets.token_urlsafe(32)
    expires_at = datetime.now(UTC) + timedelta(seconds=UPLOAD_TTL_SECONDS)
    record = {
        "principal": principal,
        "filename": filename,
        "content_type": content_type,
        "status": "pending",
        "size": None,
    }
    await redis.set(
        _RECORD_KEY.format(digest=_digest(upload_id)),
        json.dumps(record),
        ex=UPLOAD_TTL_SECONDS,
    )
    upload_url = f"{base_url}/api/v1/public/uploads/{upload_id}"
    return {
        "upload_id": upload_id,
        "upload_url": upload_url,
        "method": "PUT",
        "expires_at": expires_at.isoformat(),
        "max_bytes": UPLOAD_MAX_BYTES,
        "next_step": (
            "Send the file's raw bytes to upload_url, e.g. "
            f"curl -sS -T <file> '{upload_url}'. Then pass "
            f'{{"upload_id": "{upload_id}"}} as the file argument of the upload '
            "tool. If upload_url cannot be reached, a file up to "
            f"{INLINE_MAX_BYTES // 1024} KB can be passed inline as "
            "{content_base64, filename} instead."
        ),
    }


class UploadRefused(Exception):
    """A request the upload route turns away; ``status_code`` is its status."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


async def check_link_open(redis: Redis, *, upload_id: str) -> None:
    """Refuse a link that cannot take bytes, before the body is read.

    The route asks this first so a request holding no usable link is refused
    without buffering what it sent. :func:`receive_upload` asks again, since
    the state can change while the body arrives.
    """
    raw = await redis.get(_RECORD_KEY.format(digest=_digest(upload_id)))
    if raw is None:
        raise UploadRefused(404, UNKNOWN_LINK)
    if json.loads(raw).get("status") != "pending":
        raise UploadRefused(409, ALREADY_UPLOADED)


async def receive_upload(redis: Redis, s3: Any, *, upload_id: str, body: bytes) -> int:
    """Store the bytes sent to an upload link; a link takes one file.

    The claim key is taken with ``SET NX`` before anything is stored, so two
    concurrent requests cannot both write; it is released if storing fails, so
    the client can retry the same link.
    """
    await check_link_open(redis, upload_id=upload_id)
    if not body:
        raise UploadRefused(422, "The upload is empty.")

    digest = _digest(upload_id)
    record_key = _RECORD_KEY.format(digest=digest)
    claim_key = _CLAIM_KEY.format(digest=digest)
    if not await redis.set(claim_key, "1", nx=True, ex=UPLOAD_TTL_SECONDS):
        raise UploadRefused(409, UPLOAD_IN_PROGRESS)

    stored = await asyncio.to_thread(
        s3.upload_file,
        file_content=body,
        object_name=_staging_key(digest),
        # Stored inert: the real type travels in the record and is applied when
        # the bytes are handed to the route, which does its own checks.
        content_type=_OCTET_STREAM,
        content_disposition="attachment",
    )
    if not stored:
        await redis.delete(claim_key)
        raise UploadRefused(503, "The upload could not be stored. Try again.")

    raw = await redis.get(record_key)
    if raw is not None:
        record = json.loads(raw)
        record.update(status="ready", size=len(body))
        # ``xx``: a record that expired since the read above must stay gone — a
        # bare ``keepttl`` write would recreate it with no expiry at all.
        await redis.set(record_key, json.dumps(record), keepttl=True, xx=True)
    logger.info("mcp_upload_staged", size=len(body))
    return len(body)


@dataclass(frozen=True)
class ResolvedFile:
    filename: str
    content: bytes
    content_type: str
    #: Set when the bytes came from a staged upload, so a successful call can
    #: release it.
    digest: str | None = None


async def resolve_file_ref(
    get_redis: Callable[[], Redis],
    s3: Any,
    *,
    principal: str | None,
    field: str,
    ref: Any,
    remaining: int = CALL_MAX_BYTES,
) -> ResolvedFile:
    """Turn one file argument into bytes, or refuse with what to do instead.

    ``remaining`` is what is left of the call's :data:`CALL_MAX_BYTES`; a staged
    file larger than that is refused before it is downloaded.
    """
    if not isinstance(ref, dict):
        raise _refuse(
            field,
            "must be an object: {upload_id} from create_upload_link, or "
            "{content_base64, filename} for a small file.",
        )
    upload_id, inline = ref.get("upload_id"), ref.get("content_base64")
    if bool(upload_id) == bool(inline):
        raise _refuse(field, "pass exactly one of upload_id or content_base64.")
    declared_type = _clean_content_type(field, ref.get("content_type"))

    if inline:
        if ref.get("filename") is None:
            raise _refuse(field, "filename is required with content_base64.")
        filename = _clean_filename(field, ref["filename"])
        if not isinstance(inline, str):
            raise _refuse(field, "content_base64 must be a string.")
        # A cheap bound before decoding: base64 is 4/3 of the bytes, and line
        # breaks or a data: prefix add a little more, never double.
        if len(inline) > 2 * INLINE_MAX_BYTES:
            raise _refuse(field, _inline_too_large())
        content, data_url_type = _decode_inline(field, inline)
        if len(content) > INLINE_MAX_BYTES:
            raise _refuse(field, _inline_too_large())
        if len(content) > remaining:
            raise _refuse(field, _call_too_large())
        if not content:
            raise _refuse(field, "the file is empty.")
        return ResolvedFile(
            filename=filename,
            content=content,
            content_type=_content_type(declared_type, data_url_type, filename=filename),
        )

    if not isinstance(upload_id, str):
        raise _refuse(field, "upload_id must be a string.")
    override = ref.get("filename")
    override_name = None if override is None else _clean_filename(field, override)
    # Refused before any lookup: an upload is bound to who made it, and a call
    # with no verified caller can match nobody.
    if principal is None:
        raise _refuse(field, _unknown_upload())
    digest = _digest(upload_id)
    try:
        raw = await get_redis().get(_RECORD_KEY.format(digest=digest))
    except STORE_ERRORS:
        logger.warning("mcp_upload_lookup_failed", exc_info=True)
        raise ToolError(_UNAVAILABLE) from None
    record = json.loads(raw) if raw else None
    if record is None or record.get("principal") != principal:
        raise _refuse(field, _unknown_upload())
    if record.get("status") != "ready":
        raise _refuse(
            field,
            "nothing has been uploaded to this link yet. Send the file bytes to "
            "its upload_url first, then call this tool again.",
        )
    if (record.get("size") or 0) > remaining:
        raise _refuse(field, _call_too_large())
    content = await asyncio.to_thread(s3.download_file, _staging_key(digest))
    if not content:
        raise _refuse(
            field,
            "the uploaded file could not be read. Call create_upload_link and "
            "upload it again.",
        )
    filename = override_name or record.get("filename") or "upload"
    return ResolvedFile(
        filename=filename,
        content=content,
        content_type=_content_type(
            declared_type, record.get("content_type"), filename=filename
        ),
        digest=digest,
    )


def _inline_too_large() -> str:
    return (
        f"inline files are limited to {INLINE_MAX_BYTES // 1024} KB. Call "
        "create_upload_link and pass {upload_id} instead."
    )


def _call_too_large() -> str:
    return (
        f"the files in one call are limited to {CALL_MAX_BYTES // (1024 * 1024)} "
        "MB in total. Send fewer files per call."
    )


def _unknown_upload() -> str:
    return (
        "this upload was not found or has expired (links last "
        f"{UPLOAD_TTL_SECONDS // 60} minutes). Call create_upload_link and "
        "upload the file again."
    )


async def release_upload(redis: Redis, s3: Any, digest: str) -> None:
    await redis.delete(
        _RECORD_KEY.format(digest=digest), _CLAIM_KEY.format(digest=digest)
    )
    await asyncio.to_thread(
        s3.s3_client.delete_object, Bucket=s3.bucket_name, Key=_staging_key(digest)
    )


def sweep_staged_uploads(
    s3_client: Any, bucket: str, *, now: datetime | None = None
) -> int:
    """Delete staged objects no link can still reach; returns the count.

    Listed from S3 rather than from Redis: a record that expired leaves nothing
    there to say its object exists. An object is written after its link was
    minted and a link lives :data:`UPLOAD_TTL_SECONDS` from minting, so any
    object older than that belongs to a link that has expired.
    """
    cutoff = (now or datetime.now(UTC)) - timedelta(seconds=UPLOAD_TTL_SECONDS)
    stale: list[dict[str, str]] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=STAGING_PREFIX):
        stale.extend(
            {"Key": obj["Key"]}
            for obj in page.get("Contents", [])
            if obj["LastModified"] < cutoff
        )
    for i in range(0, len(stale), 1000):
        s3_client.delete_objects(Bucket=bucket, Delete={"Objects": stale[i : i + 1000]})
    if stale:
        logger.info("mcp_uploads_swept", deleted=len(stale))
    return len(stale)


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------

FileFieldKind = Literal["one", "many"]


def _is_binary(schema: Any) -> bool:
    return isinstance(schema, dict) and (
        schema.get("contentMediaType") == _OCTET_STREAM
        or schema.get("format") == "binary"
    )


def _file_field_kind(schema: Any) -> FileFieldKind | None:
    """How many files a field takes, or ``None`` if it is not a file field.

    Covers the three shapes FastAPI emits for ``UploadFile``: bare, optional
    (``anyOf`` with null) and ``list[UploadFile]`` (an array of binaries).
    """
    if not isinstance(schema, dict):
        return None
    if _is_binary(schema):
        return "one"
    if schema.get("type") == "array" and _is_binary(schema.get("items")):
        return "many"
    for variant in schema.get("anyOf") or ():
        if kind := _file_field_kind(variant):
            return kind
    return None


def _swap_binary(schema: dict[str, Any]) -> dict[str, Any]:
    if _is_binary(schema):
        swapped = copy.deepcopy(FILE_REF_SCHEMA)
        if "title" in schema:
            swapped["title"] = schema["title"]
        if schema.get("description"):
            # The route's own words say which file ("Front of CDL image").
            own = schema["description"].rstrip(". ")
            swapped["description"] = f"{own}. {FILE_REF_SCHEMA['description']}"
        return swapped
    out = dict(schema)
    if out.get("type") == "array" and _is_binary(out.get("items")):
        out["items"] = _swap_binary(out["items"])
    if "anyOf" in out:
        out["anyOf"] = [
            _swap_binary(v) if isinstance(v, dict) else v for v in out["anyOf"]
        ]
    return out


def _multipart_route(tool: Any) -> Any | None:
    # ``_route`` is FastMCP's own attribute on an OpenAPI tool. If a release
    # renames it, nothing is found here and the tools stay as they were —
    # tests/integration/test_mcp_file_uploads.py fails on exactly that.
    route = getattr(tool, "_route", None)
    body = getattr(route, "request_body", None)
    content = getattr(body, "content_schema", None) or {}
    return route if "multipart/form-data" in content else None


def file_fields(tool: Any) -> dict[str, FileFieldKind]:
    """File fields of a multipart OpenAPI tool, by argument name."""
    if _multipart_route(tool) is None:
        return {}
    props = (tool.parameters or {}).get("properties") or {}
    return {
        name: kind
        for name, schema in props.items()
        if (kind := _file_field_kind(schema))
    }


def rewrite_parameters(
    parameters: dict[str, Any], fields: dict[str, FileFieldKind]
) -> dict[str, Any]:
    out = copy.deepcopy(parameters)
    props = out.get("properties") or {}
    for name in fields:
        props[name] = _swap_binary(props[name])
    return out


class FileFieldSchema(Transform):
    """Advertise :data:`FILE_REF_SCHEMA` in place of each octet-stream field."""

    def __init__(self, fields_by_tool: dict[str, dict[str, FileFieldKind]]) -> None:
        self.fields_by_tool = fields_by_tool

    def _apply(self, tool: Tool) -> Tool:
        fields = self.fields_by_tool.get(tool.name)
        if not fields:
            return tool
        return tool.model_copy(
            update={"parameters": rewrite_parameters(tool.parameters, fields)}
        )

    async def list_tools(self, tools: Sequence[Tool]) -> Sequence[Tool]:
        return [self._apply(t) for t in tools]

    async def get_tool(
        self, name: str, call_next: GetToolNext, *, version: VersionSpec | None = None
    ) -> Tool | None:
        tool = await call_next(name, version=version)
        return self._apply(tool) if tool is not None else None


# ---------------------------------------------------------------------------
# Request rewrite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MultipartRoute:
    method: str
    pattern: re.Pattern[str]
    fields: dict[str, FileFieldKind]


def _path_pattern(template: str) -> re.Pattern[str]:
    parts = re.split(r"(\{[^}]+\})", template)
    return re.compile(
        "^"
        + "".join("[^/]+" if p.startswith("{") else re.escape(p) for p in parts)
        + "$"
    )


def _form_value(value: Any) -> str | list[str]:
    """A JSON argument as multipart text. A list becomes repeated fields, which
    is how FastAPI reads a ``list[...]`` form field; FastAPI parses
    ``"true"``/``"false"`` and digits back into the declared types."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return [v if isinstance(v, str) else json.dumps(v) for v in value]
    if isinstance(value, dict):
        return json.dumps(value)
    return str(value)


def _literal(text: str) -> Any:
    """A file reference as fastmcp 4 stringified it (``str(dict)``), read back."""
    stripped = text.lstrip()
    if stripped[:1] in ("{", "["):
        try:
            return ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return text
    return text


def _arguments_from_request(
    request: httpx2.Request, route: _MultipartRoute
) -> dict[str, Any] | None:
    """The tool arguments the proxy put in ``request``, or ``None`` to leave it.

    fastmcp 3 sent a JSON body. fastmcp 4 already encodes a multipart route as
    ``multipart/form-data`` itself, with each non-string value written as
    ``str(value)``: a file reference arrives as the text of a Python dict, a list
    of dicts as the text of a list, a list of strings as repeated fields. Both
    shapes are read back into ``{argument: value}`` here. A request that already
    carries a real file part (``filename`` set) is left alone.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
        try:
            body = json.loads(request.content or b"null")
        except ValueError:
            return None
        return body if isinstance(body, dict) else None
    if not content_type.startswith("multipart/form-data"):
        return None
    header = b"Content-Type: " + content_type.encode() + bytes([13, 10, 13, 10])
    message = BytesParser(policy=email.policy.HTTP).parsebytes(header + request.content)
    if not message.is_multipart():
        return None
    texts: dict[str, list[str]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not isinstance(name, str):
            return None
        if part.get_filename() is not None:
            return None
        payload = part.get_payload(decode=True) or b""
        texts.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))
    if not any(name in route.fields for name in texts):
        return None
    body: dict[str, Any] = {}
    for name, values in texts.items():
        kind = route.fields.get(name)
        if kind is None:
            body[name] = values if len(values) > 1 else values[0]
        elif kind == "many":
            items = [_literal(v) for v in values]
            body[name] = items[0] if len(items) == 1 else items
        else:
            body[name] = _literal(values[0])
    return body


class FileBridge:
    """The multipart routes of one MCP server, and the hook that feeds them.

    Created before ``FastMCP.from_fastapi`` so its hook can be handed to the
    proxy's client; :meth:`install` then reads the server's tools.
    """

    def __init__(self) -> None:
        self._routes: list[_MultipartRoute] = []

    def install(self, server: FastMCP) -> None:
        """Register the file-field schema and the upload tool on ``server``.

        Call after every route is registered and before ``TagFilter``, so the
        upload tool's ``agent:`` tag is among the ones it reveals.
        """
        from src.mcp.tag_filter import list_tools_sync  # noqa: PLC0415

        by_tool: dict[str, dict[str, FileFieldKind]] = {}
        for tool in list_tools_sync(server):
            fields = file_fields(tool)
            if not fields:
                continue
            route = _multipart_route(tool)
            self._routes.append(
                _MultipartRoute(route.method.upper(), _path_pattern(route.path), fields)
            )
            by_tool[tool.name] = fields
        server.add_transform(FileFieldSchema(by_tool))
        server.tool(create_upload_link, name=UPLOAD_TOOL_NAME, tags={UPLOAD_TOOL_TAG})

    def _match(self, request: httpx2.Request) -> _MultipartRoute | None:
        path = request.url.path
        for route in self._routes:
            if route.method == request.method and route.pattern.match(path):
                return route
        return None

    async def rewrite_multipart_request(self, request: httpx2.Request) -> None:
        """httpx request hook: JSON body → the multipart form the route expects.

        Leaves every request it does not recognise untouched. Raises
        :class:`ToolError` saying what to do when a file reference does not
        resolve; FastMCP hands that to the model verbatim.
        """
        route = self._match(request)
        if route is None:
            return
        body = _arguments_from_request(request, route)
        if body is None:
            return

        from fleetmule_core.integrations.s3.s3_service import (  # noqa: PLC0415
            get_s3_service,
        )

        s3 = get_s3_service()
        principal = current_principal()
        data: dict[str, str | list[str]] = {}
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        digests: list[str] = []
        total = 0
        # Opened only if a reference needs it, so inline files work without Redis.
        redis: Redis | None = None

        def get_redis() -> Redis:
            nonlocal redis
            if redis is None:
                redis = make_redis()
            return redis

        try:
            for name, value in body.items():
                kind = route.fields.get(name)
                if kind is None:
                    if value is not None:
                        data[name] = _form_value(value)
                    continue
                if value is None:
                    continue
                if kind == "many" and not isinstance(value, list):
                    raise _refuse(name, "must be a list of files.")
                for ref in value if kind == "many" else [value]:
                    resolved = await resolve_file_ref(
                        get_redis,
                        s3,
                        principal=principal,
                        field=name,
                        ref=ref,
                        remaining=CALL_MAX_BYTES - total,
                    )
                    total += len(resolved.content)
                    part = (resolved.filename, resolved.content, resolved.content_type)
                    files.append((name, part))
                    if resolved.digest:
                        digests.append(resolved.digest)
        finally:
            if redis is not None:
                await redis.aclose()

        encoded = httpx2.Request(request.method, request.url, data=data, files=files)
        content = encoded.read()
        request.headers["Content-Type"] = encoded.headers["Content-Type"]
        request.headers["Content-Length"] = str(len(content))
        request.stream = httpx2.ByteStream(content)
        # ``content`` is cached on first read; keep it in step with the stream so
        # anything reading it later sees what was actually sent.
        request._content = content
        if digests:
            request.extensions = {**request.extensions, _EXTENSION_KEY: digests}


async def release_consumed_uploads(response: httpx2.Response) -> None:
    """httpx response hook: delete staged uploads a successful call consumed.

    Best effort: a failure here leaves the object for
    :func:`sweep_staged_uploads` and never fails a call that already succeeded.
    """
    digests = response.request.extensions.get(_EXTENSION_KEY)
    if not digests or not response.is_success:
        return
    try:
        from fleetmule_core.integrations.s3.s3_service import (  # noqa: PLC0415
            get_s3_service,
        )

        s3 = get_s3_service()
        redis = make_redis()
        try:
            for digest in digests:
                await release_upload(redis, s3, digest)
        finally:
            await redis.aclose()
    except Exception:
        logger.warning("mcp_upload_release_failed", count=len(digests), exc_info=True)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def redact_inline_content(value: Any) -> Any:
    """Replace every ``content_base64`` in a tool's arguments with its size.

    Inline files are customer documents; the tool-call log and the usage table
    record the arguments, and must not record those.
    """
    if isinstance(value, dict):
        return {
            k: f"[{_decoded_size(v)} bytes inline]"
            if k == "content_base64" and isinstance(v, str)
            else redact_inline_content(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_inline_content(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# The upload tool
# ---------------------------------------------------------------------------


async def create_upload_link(filename: str, content_type: str | None = None) -> dict:
    """Get a single-use link to upload a file, for any tool that takes a file.

    Send the raw bytes to upload_url from wherever the file is (e.g. curl -T in
    a code sandbox), then pass {upload_id} as that tool's file argument. Links
    expire after an hour. A file up to 256 KB can instead be passed inline as
    {content_base64, filename}.
    """
    principal = current_principal()
    if principal is None:
        raise ToolError("Sign in to Fleetmule to upload files.")
    clean_name = _clean_filename(UPLOAD_TOOL_NAME, filename)
    clean_type = _clean_content_type(UPLOAD_TOOL_NAME, content_type)
    request_url = None
    try:
        from fastmcp.server.dependencies import get_http_request  # noqa: PLC0415

        request_url = str(get_http_request().base_url)
    except Exception:
        pass
    redis: Redis | None = None
    try:
        redis = make_redis()
        return await create_upload(
            redis,
            principal=principal,
            filename=clean_name,
            content_type=clean_type,
            base_url=public_base_url(request_url),
        )
    except STORE_ERRORS:
        logger.warning("mcp_upload_link_failed", exc_info=True)
        raise ToolError(_UNAVAILABLE) from None
    finally:
        if redis is not None:
            await redis.aclose()
