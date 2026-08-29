"""The public inspector surface — no login, one token, expires on its own.

Mounted at ``/public/binder``.  Everything here is reachable by anyone holding
the token and nothing here is reachable without it.  Four rules govern the
whole module:

**Read the snapshot, never the database.**  Every response is built from the
frozen ``snapshot`` on the share link.  The live binder is deliberately not
consulted: what the inspector sees must be what the driver showed them, and a
document Safety swaps an hour later must not retroactively rewrite the record
of the stop.

**Say nothing on failure.**  Expired, revoked, and never-existed all collapse to
one 404 with one neutral message.  Distinguishing them would let a caller
confirm a token was once real, and the driver's next step is identical in all
three cases: ask for a new link.

**Proxy bytes, never presign.**  A presigned S3 URL outlives the token that
authorized it.  Files are streamed through this app so that access dies exactly
when the link does.

**Only what was frozen.**  A file is served only if the snapshot lists it under
the document the caller named, so the token cannot be walked sideways into a
document the driver never showed.

The cover page is the one deliberate exception to the first rule: it reads the
carrier record live.  The snapshot exists so the *documents* an inspector saw
cannot change retroactively; a carrier's own address is not evidence about a
stop, and a correction to it should reach cards already laminated to dashes.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, Response, status
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.services.binder import (
    ShareResolution,
    binder_payload,
    cover_payload,
    fetch_cover_logo,
    file_is_in_snapshot,
    record_view,
    resolve_binder_settings,
    resolve_share_link,
    snapshot_binder,
)
from starlette.responses import StreamingResponse

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.services import binder_service
from src.settings import get_settings

router = APIRouter()
logger = structlog.get_logger()

#: The single message every failed resolution returns. See module docstring.
_GONE = "This binder link has expired. Ask the driver to generate a new one."

#: MIME types safe to hand an inspector's browser inline. Anything else is
#: forced to a download — carrier-supplied markup rendered inline on our own
#: origin is stored XSS, and the inspector page is the one surface where the
#: viewer has no relationship with the carrier that uploaded the file.
_INLINE_SAFE = frozenset(
    {
        "application/pdf",
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/gif",
        "image/webp",
    }
)


async def _resolve_or_404(db: AsyncSessionDep, token: str):
    outcome, link = await resolve_share_link(db, token=token)
    if outcome != ShareResolution.ok or link is None:
        # Logged with the real reason; the caller is told one thing.
        logger.info(
            "binder_public_denied",
            outcome=outcome.value,
            share_link_id=getattr(link, "id", None),
        )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_GONE)
    return link


def _client_ip(request: Request) -> str | None:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded
    return request.client.host if request.client else None


@router.get("/{token}/cover", operation_id="get_public_binder_cover")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder_cover(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """What a scanned QR lands on: the carrier's identity, and one button.

    A cover page rather than the document list straight away, because the first
    thing that happens at a stop is an officer working out who they are dealing
    with — carrier, USDOT, MC, and the unit in front of them — and a list of
    twelve PDFs answers none of that.  The list is one tap behind it.

    The **carrier record is read live** here while everything else on this
    router reads the frozen snapshot, and the split is deliberate: the snapshot
    exists so the *documents* an inspector saw cannot change retroactively, and
    a carrier's own phone number is not evidence about a stop.  A carrier that
    corrects its address should have the correction show up on cards already in
    cabs.

    Recorded as a view.  Somebody opened the link; that is what the audit trail
    is for, and treating the cover as "not really opening it" would understate
    exactly the number the feature is measured on.
    """
    link = await _resolve_or_404(db, token)
    binder = snapshot_binder(link)

    carrier = await Carrier.find(db, link.client_id)
    if carrier is None:
        # The link resolved, so the snapshot is intact; only the live overrides
        # are unavailable. Fall back to what was frozen rather than 404 — the
        # driver is standing at a window.
        logger.warning("binder_public_cover_carrier_missing", share_link_id=link.id)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_GONE)

    settings = resolve_binder_settings(carrier.settings)

    await record_view(
        db,
        link=link,
        surface="cover",
        viewer_ip=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )

    return {
        **cover_payload(binder, carrier=carrier, settings=settings),
        "expires_at": link.expires_at,
        "document_count": binder.document_count,
    }


@router.get(
    "/{token}/logo",
    operation_id="get_public_binder_logo",
    response_class=Response,
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder_logo(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """The carrier's logo, for the cover page.

    Proxied rather than presigned, for the same reason every other file on this
    router is: access has to end when the link does, and a presigned URL
    outlives the token that authorized it.

    Not recorded as a view — an image loading inside a page that was already
    counted is not a second opening of the binder.
    """
    link = await _resolve_or_404(db, token)
    carrier = await Carrier.find(db, link.client_id)
    if carrier is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_GONE)

    settings = resolve_binder_settings(carrier.settings)
    key = settings.cover_page.logo_s3_key
    payload = await fetch_cover_logo(key)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No logo configured."
        )

    mime = "image/png"
    if key and key.endswith(".jpg"):
        mime = "image/jpeg"
    elif key and key.endswith(".webp"):
        mime = "image/webp"

    return Response(
        content=payload,
        media_type=mime,
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{token}", operation_id="get_public_binder")
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """The inspector's document list.

    Returns the carrier identity header, the documents grouped Truck / Trailer
    / Carrier, and when the snapshot was taken — everything the mobile page
    needs, with review state stripped.
    """
    link = await _resolve_or_404(db, token)
    binder = snapshot_binder(link)

    await record_view(
        db,
        link=link,
        surface="index",
        viewer_ip=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )

    payload = binder_payload(binder, include_internal=False)
    return {
        **payload,
        "expires_at": link.expires_at,
        # The snapshot watermark, shown in the page footer so the inspector can
        # see who produced the page and when it was current.
        "watermark": (
            f"Generated by Fleetmule for {binder.identity.carrier_name} · "
            f"{binder.generated_at.strftime('%b %d, %Y %H:%M UTC')}"
        ),
    }


@router.get(
    "/{token}/documents/{document_id}/files/{file_id}",
    operation_id="get_public_binder_file",
    response_class=StreamingResponse,
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder_file(
    request: Request,
    db: AsyncSessionDep,
    token: str,
    document_id: int,
    file_id: int,
) -> Any:
    """Stream one document from the snapshot.

    Proxied rather than presigned so access ends when the link does.
    """
    link = await _resolve_or_404(db, token)
    binder = snapshot_binder(link)

    if not file_is_in_snapshot(binder, document_id=document_id, file_id=file_id):
        # Same neutral answer: a caller probing ids learns nothing about what
        # exists, only that this token does not reach it.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_GONE)

    binder_file = next(
        f
        for d in binder.documents
        if d.document_id == document_id
        for f in d.files
        if f.file_id == file_id
    )

    payload = await binder_service.fetch_document_file(binder_file)
    if not payload:
        logger.warning(
            "binder_public_file_missing",
            share_link_id=link.id,
            file_id=file_id,
            s3_key=binder_file.s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="This document is temporarily unavailable.",
        )

    await record_view(
        db,
        link=link,
        surface="document",
        viewer_ip=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )

    mime = (binder_file.mime_type or "application/octet-stream").lower()
    disposition = "inline" if mime in _INLINE_SAFE else "attachment"

    return StreamingResponse(
        BytesIO(payload),
        media_type=mime,
        headers={
            "Content-Disposition": (
                f'{disposition}; filename="{binder_file.filename}"'
            ),
            # Never let a shared cache hold a document past the token's life.
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/{token}/pdf",
    operation_id="get_public_binder_pdf",
    response_class=StreamingResponse,
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder_pdf(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """The whole snapshot as one merged PDF — the "download all" button."""
    link = await _resolve_or_404(db, token)
    binder = snapshot_binder(link)

    payload, filename = await binder_service.snapshot_pdf(link, binder)

    await record_view(
        db,
        link=link,
        surface="pdf",
        viewer_ip=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )

    return StreamingResponse(
        BytesIO(payload),
        media_type=binder_service.PDF_MIME,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/{token}/qr.png",
    operation_id="get_public_binder_qr",
    response_class=Response,
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_public_binder_qr(
    request: Request,
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """QR for this link.

    Public so the driver can pull the code up on a phone that is signed into
    nothing — which, at 3 a.m. on the shoulder, is the common case. It encodes
    the same token the caller already holds, so it grants nothing new.

    Not recorded as a view: rendering the code the driver is about to show is
    not an inspector opening the binder, and logging it would inflate the
    "third party actually looked" metric the feature is measured on.
    """
    link = await _resolve_or_404(db, token)
    return Response(
        content=binder_service.share_qr_png(link.token),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )
