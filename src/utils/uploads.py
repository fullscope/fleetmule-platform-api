"""Reading an uploaded file without trusting its size."""

from __future__ import annotations

from fastapi import HTTPException, UploadFile, status

from src.utils.filenames import detect_content_type


async def read_upload(
    file: UploadFile,
    *,
    max_bytes: int,
    too_large_detail: str | None = None,
    allow_empty: bool = False,
) -> bytes:
    """The bytes of *file*, refused with 413 above *max_bytes* and 400 if empty.

    ``file.read()`` loads the whole upload into memory before a size check can
    run, so a 200 MB body cost 200 MB of RAM on a one-worker task before being
    refused (ENG-1041). This refuses on the declared size when Starlette knows
    it, and otherwise reads one byte past the limit and no further, so memory
    is bounded by the limit whatever the client claims.

    An empty file is refused unless *allow_empty*: it can fill a
    required-document slot while holding nothing.
    """
    detail = too_large_detail or (
        f"File size exceeds maximum allowed size of {max_bytes // (1024 * 1024)}MB"
    )
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=detail
        )
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=detail
        )
    if not content and not allow_empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="The file is empty."
        )
    return content


# What the vision scans can read: images and PDFs. HEIC/HEIF are here because
# phones send CDL photos that way; the sniffer does not know them, so they pass
# on the declared type, as TIFF does on the vehicle registration scan.
SCAN_MEDIA_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/gif",
        "image/tiff",
        "image/bmp",
        "image/heic",
        "image/heif",
        "application/pdf",
    }
)


def require_scannable(
    content: bytes,
    declared_type: str | None,
    *,
    allowed: frozenset[str] = SCAN_MEDIA_TYPES,
    detail: str = "Upload a photo, scan or PDF of the document",
) -> str:
    """The type of *content*, refused with 400 unless a scan can read it.

    ``preprocess_image`` returns bytes it cannot open unchanged, so anything
    else reached the vision model labelled as an image and its error surfaced
    as an unhandled 500 (ENG-1041). The bytes decide; the declared type is the
    fallback for formats the sniffer does not recognise.
    """
    declared = (declared_type or "").split(";")[0].strip().lower()
    kind = detect_content_type(content) or declared
    if kind not in allowed:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
    return kind
