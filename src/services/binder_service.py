"""App-specific glue for the truck binder.

Almost everything the binder does lives in ``fleetmule_core.services.binder``:
composition, the merged PDF, the S3-backed render cache, share links, QR.  What
is left here is the part that genuinely cannot live in core — the URLs, which
depend on where *this* app's frontend is deployed.

The PDF cache in particular is deliberately not re-implemented here: the driver
portal API renders the same binders, and two caches would mean two keys and,
eventually, a driver and an inspector holding visibly different PDFs of the
same truck.
"""

from __future__ import annotations

from fleetmule_core.models.binder import BinderShareLink
from fleetmule_core.services.binder import (
    PDF_MIME,
    Binder,
    BinderFile,
    build_binder_pdf,
    cache_key,
    fetch_binder_file,
    render_qr_png,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.settings import get_settings
from src.utils.s3_keys import may_download_document_key

__all__ = [
    "PDF_MIME",
    "build_binder_pdf",
    "cab_card_url",
    "cover_url",
    "fetch_document_file",
    "share_qr_png",
    "share_url",
    "snapshot_pdf",
]


# ---------------------------------------------------------------------------
# URLs — the only genuinely app-specific part
# ---------------------------------------------------------------------------


def share_url(token: str) -> str:
    """The public URL an inspector opens.

    Served by the platform web app rather than the driver portal: the audience
    is a third party with no Fleetmule relationship, and the page must not look
    like something they are expected to sign into.
    """
    base = (get_settings().FRONTEND_BASE_URL or "").rstrip("/")
    return f"{base}/binder/{token}"


def cover_url(token: str) -> str:
    """Where a scanned QR actually lands.

    The same page as ``share_url`` — the cover is a state of the public binder
    route, not a second route.  One URL is what makes a printed card reusable:
    a card whose code pointed at a cover page would stop working the day a
    carrier switched the cover off, and the cards are laminated to a dash.
    """
    return share_url(token)


def share_qr_png(token: str) -> bytes:
    """QR for a share link, ready to attach to a chat message."""
    return render_qr_png(share_url(token))


def cab_card_url(client_id: int, vehicle_id: int) -> str:
    """Permanent in-cab QR target.

    Unlike a share link this carries no token and freezes nothing — it lands on
    a page that asks the driver to identify themselves and then composes a
    *fresh* binder.  That is what makes the printed card in the cab "live": the
    documents it produces are whatever Safety has on file at the moment of the
    scan, not whatever they were when the card was printed.
    """
    base = (get_settings().FRONTEND_BASE_URL or "").rstrip("/")
    return f"{base}/binder/cab/{client_id}/{vehicle_id}"


# ---------------------------------------------------------------------------
# Thin wrappers over core
# ---------------------------------------------------------------------------


async def snapshot_pdf(link: BinderShareLink, binder: Binder) -> tuple[bytes, str]:
    """The merged PDF for a share link's frozen snapshot.

    Renders through the same cache as the live binder — a snapshot and the
    binder that produced it share a fingerprint until the documents change, so
    the common case (driver downloads, then the inspector downloads) is one
    render.  ``pdf_s3_key`` is recorded on the link so the manager audit view
    can say the PDF exists without probing the bucket.
    """
    payload, filename = await build_binder_pdf(binder)
    if link.pdf_s3_key is None:
        link.pdf_s3_key = cache_key(binder)
    return payload, filename


async def fetch_document_file(
    db: AsyncSession, binder_file: BinderFile, carrier_id: int
) -> bytes | None:
    """One binder file's bytes, for the proxied per-document download.

    Proxied rather than presigned on purpose: a presigned S3 URL outlives the
    share token that authorized it, which would leave an inspector holding a
    working link to a carrier's document after the binder link had expired.

    ``None`` for a file the document download route would not serve this
    carrier: document file keys were taken from a request body before that
    was checked, and a binder share link reaches people outside the carrier.
    """
    if not await may_download_document_key(db, binder_file.s3_key, carrier_id):
        return None
    return await fetch_binder_file(binder_file)
