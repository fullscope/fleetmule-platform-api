"""Where an MCP client sends a file's bytes — no login, one token.

Mounted at ``/public/uploads``. The other half of the ``create_upload_link``
MCP tool (``src/mcp/file_bridge.py``): the tool mints a link bound to the
caller, the client sends the bytes here from wherever it runs code, then passes
the link's id as the file argument of an upload tool.

**The token is the whole of the authority**, as on the other public routes.
It is unguessable, stored only as a SHA-256, takes one file, and expires in an
hour. It grants exactly one thing: putting bytes into a staging slot that only
the principal who minted it can then file. Nothing here reads the database.

**Say nothing about a token that does not resolve.** Unknown, expired and
already-released tokens are one 404 with one message. A token that does
resolve has already told its holder it was real, so a link that already holds
a file says so with a 409 and what to do next.

**Lenient about how the bytes arrive.** The tool asks for the raw file as the
body of a ``PUT``, but a model reaching for curl writes ``-F file=@…`` about as
often as ``-T``. Stored raw, that multipart envelope would become the
document — a corrupt file filed without any error — so a multipart body is
unwrapped to its one file, and ``POST`` is taken as well as ``PUT``.

**Deliberately untagged**: an agent tool here would be a model posting bytes it
cannot produce.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from src.api.v1.endpoints.auth import limiter
from src.mcp import file_bridge
from src.settings import get_settings

logger = structlog.get_logger(__name__)

router = APIRouter()

#: Room for a multipart envelope around a file at the cap: boundaries and part
#: headers, which are a few hundred bytes in practice.
_ENVELOPE_ALLOWANCE = 64 * 1024


async def _read_capped(request: Request, cap: int) -> bytes:
    """The body, refused as soon as it passes ``cap`` rather than after."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > cap:
        raise _too_large()
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cap:
            raise _too_large()
        chunks.append(chunk)
    return b"".join(chunks)


def _too_large() -> HTTPException:
    limit_mb = file_bridge.UPLOAD_MAX_BYTES // (1024 * 1024)
    return HTTPException(
        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        detail=f"File exceeds the {limit_mb}MB limit.",
    )


async def _file_bytes(request: Request, body: bytes) -> bytes:
    """The file in ``body``: the body itself, or the one file in a multipart
    envelope. Either way held to :data:`file_bridge.UPLOAD_MAX_BYTES`."""
    content = body
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        content = await _unwrap_multipart(request, body)
    if len(content) > file_bridge.UPLOAD_MAX_BYTES:
        raise _too_large()
    return content


async def _unwrap_multipart(request: Request, body: bytes) -> bytes:
    async def stream():
        yield body

    try:
        form = await MultiPartParser(request.headers, stream()).parse()
    except MultiPartException as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The multipart body could not be read. Send the raw file as "
            "the request body instead.",
        ) from exc
    try:
        uploads = [v for _, v in form.multi_items() if isinstance(v, UploadFile)]
        if len(uploads) != 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Send exactly one file: the raw bytes as the request body, "
                "or one file field in a multipart form.",
            )
        return await uploads[0].read()
    finally:
        await form.close()


@router.api_route("/{token}", methods=["PUT", "POST"], include_in_schema=False)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_UPLOAD)
async def put_upload(request: Request, token: str) -> Any:
    redis = None
    try:
        redis = file_bridge.make_redis()
        await file_bridge.check_link_open(redis, upload_id=token)
        body = await _read_capped(
            request, file_bridge.UPLOAD_MAX_BYTES + _ENVELOPE_ALLOWANCE
        )
        size = await file_bridge.receive_upload(
            redis,
            get_s3_service(),
            upload_id=token,
            body=await _file_bytes(request, body),
        )
    except file_bridge.UploadRefused as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except file_bridge.STORE_ERRORS as exc:
        logger.warning("public_upload_store_unavailable", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The upload could not be stored. Try again.",
        ) from exc
    finally:
        if redis is not None:
            await redis.aclose()
    return {
        "status": "uploaded",
        "size": size,
        "next_step": "Pass this link's upload_id as the upload tool's file argument.",
    }
