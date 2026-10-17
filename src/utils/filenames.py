"""Filename sanitization utilities for file uploads."""

import os
import re
import unicodedata

from fleetmule_core.utils.html_documents import (
    HTML_CONTENT_TYPE,
    has_html_extension,
    is_inline_unsafe,
    is_markup_content_type,
    looks_like_html,
    storage_headers,
)

__all__ = [
    "HTML_CONTENT_TYPE",
    "content_disposition_filename",
    "detect_content_type",
    "is_inline_unsafe",
    "is_markup_content_type",
    "resolve_content_type",
    "sanitize_filename",
    "sanitize_s3_segment",
    "storage_headers",
]

# Magic byte signatures for common MIME types
_MAGIC_BYTES: list[tuple[bytes, int, str]] = [
    (b"%PDF", 0, "application/pdf"),
    (b"\xff\xd8\xff", 0, "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", 0, "image/png"),
    (b"GIF87a", 0, "image/gif"),
    (b"GIF89a", 0, "image/gif"),
    (b"RIFF", 0, "image/webp"),  # further verified by offset 8
    (b"\xd0\xcf\x11\xe0", 0, "application/msword"),  # OLE2 compound doc (.doc)
    (b"PK\x03\x04", 0, "application/zip"),
    (b"\x1f\x8b", 0, "application/gzip"),
    (b"BM", 0, "image/bmp"),
    (b"\x00\x00\x01\x00", 0, "image/x-icon"),
]


def detect_content_type(content: bytes) -> str | None:
    """Detect MIME type from file magic bytes.

    Returns the detected MIME type string, or None if unrecognized.
    Note: DOCX/XLSX files are ZIP containers and will return
    ``application/zip`` — callers must handle that case if they need
    the more specific Office MIME type.

    HTML has no magic bytes, so it is sniffed from the leading markup *after*
    every binary signature has been ruled out.  Detecting it here rather than
    trusting the browser's header means an ``.html`` upload is typed
    ``text/html`` — and therefore kept out of inline rendering — even when it
    arrives as ``application/octet-stream`` or claims to be an image.
    """
    for magic, offset, mime in _MAGIC_BYTES:
        end = offset + len(magic)
        if len(content) >= end and content[offset:end] == magic:
            if mime == "image/webp":
                # Confirm WEBP signature at offset 8
                if len(content) >= 12 and content[8:12] == b"WEBP":
                    return mime
                # RIFF but not WEBP — skip
                continue
            return mime
    if looks_like_html(content):
        return HTML_CONTENT_TYPE
    return None


# Office formats use ZIP container — trust header when it claims Office
_OFFICE_MIMES: set[str] = {
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel",
}


def resolve_content_type(
    content: bytes, header_content_type: str, filename: str | None = None
) -> str:
    """Resolve actual content type using magic bytes, falling back to header.

    Handles the DOCX/XLSX edge case where ZIP magic bytes should trust the
    header when it claims an Office format.

    When *filename* is supplied, an ``.html``/``.htm`` upload whose markup
    starts with a fragment (``<table>`` rather than ``<html>``) is still typed
    ``text/html`` instead of falling back to whatever the browser sent.
    """
    detected = detect_content_type(content)
    if detected == "application/zip" and header_content_type in _OFFICE_MIMES:
        return header_content_type
    if detected is None and has_html_extension(filename):
        return HTML_CONTENT_TYPE
    return detected or header_content_type


def sanitize_s3_segment(value: str, *, fallback: str = "general") -> str:
    """Sanitize a string for use as an S3 key path segment.

    Unlike sanitize_filename, this preserves spaces and parentheses
    so that document_type labels remain human-readable.
    Replaces only characters unsafe in S3 keys or that enable path traversal.
    """
    value = value.replace("\\", "/")
    value = os.path.basename(value)  # strip path components
    value = unicodedata.normalize("NFKD", value)
    # Remove control chars and S3-problematic chars, but keep spaces and parens
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f\x80-\x9f]', "_", value)
    value = value.strip(". _")
    return value if value else fallback


def sanitize_filename(filename: str, *, fallback: str = "untitled") -> str:
    """Sanitize a user-supplied filename for safe use in S3 keys.

    - Strips path components (e.g., ``../../evil.pdf`` → ``evil.pdf``)
    - Normalizes Unicode to NFKD
    - Removes control characters and problematic characters
    - Falls back to *fallback* if the result is empty after sanitization
    - Preserves the file extension
    """
    # Normalize backslashes to forward slashes so os.path.basename strips
    # Windows-style path components on all platforms (including Linux).
    filename = filename.replace("\\", "/")

    # Strip any path components — only keep the basename
    filename = os.path.basename(filename)

    # Normalize Unicode
    filename = unicodedata.normalize("NFKD", filename)

    # Remove control characters (C0, C1, DEL) and common problematic chars
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f\x80-\x9f]', "_", filename)

    # Collapse consecutive underscores/dots/spaces
    filename = re.sub(r"[_\s]+", "_", filename)

    # Strip leading/trailing dots and whitespace (prevent hidden files)
    filename = filename.strip(". _")

    filename = _truncate_keeping_extension(filename, MAX_FILENAME_BYTES)
    return filename if filename else fallback


# What a stored name has to fit: every attachment table's ``filename`` column is
# VARCHAR(255) and ``mime_type`` VARCHAR(100) (fleetmule-core models), and the
# whole S3 key is at most 1024 bytes, prefix included. A longer value used to
# fail the INSERT after the object was already written: an unhandled 500 and an
# orphaned object (ENG-1041). Bytes rather than characters, because one emoji is
# four of them in a key.
MAX_FILENAME_BYTES = 200
MAX_MIME_TYPE_LENGTH = 100

# An extension longer than this is treated as part of the name when truncating.
_MAX_EXTENSION_BYTES = 16


def _truncate_keeping_extension(name: str, max_bytes: int) -> str:
    """*name* cut to *max_bytes* of UTF-8, keeping a short extension whole."""
    if len(name.encode()) <= max_bytes:
        return name
    stem, ext = os.path.splitext(name)
    if len(ext.encode()) > _MAX_EXTENSION_BYTES:
        stem, ext = name, ""
    budget = max_bytes - len(ext.encode())
    # ``ignore`` drops a multi-byte character the cut landed inside.
    stem = stem.encode()[:budget].decode(errors="ignore").rstrip(". _")
    return f"{stem}{ext}"


def storable_mime_type(content_type: str | None) -> str:
    """*content_type* if it fits the ``mime_type`` column, else a generic type.

    Only a client's header can be this long; every type detected from bytes is
    short. The generic type is never served inline, so nothing that relied on
    the header is lost.
    """
    if content_type and len(content_type) <= MAX_MIME_TYPE_LENGTH:
        return content_type
    return "application/octet-stream"


# Typographic punctuation NFKD leaves alone, mapped to its ASCII look-alike so
# "Contract — Solo" downloads as "Contract - Solo" rather than "Contract  Solo".
_ASCII_PUNCTUATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": "'",
        "\u201d": "'",
        "\u201e": "'",
        "\u2026": "...",
    }
)


def content_disposition_filename(filename: str, *, fallback: str) -> str:
    """An ASCII-only filename safe for a presigned URL's Content-Disposition.

    The filename becomes S3's ``response-content-disposition`` parameter, and S3
    rejects the GET with a 400 ("Header value cannot be represented using
    ISO-8859-1") when it holds a character outside Latin-1, such as the em dash
    in a template named "FM Contract — Owner-Operator [Solo]". The browser then
    shows "Unable to display PDF" / "Download failed" although the object is
    there. Quotes and backslashes are dropped too: they would end the quoted
    ``filename="..."`` value early.
    """
    value = unicodedata.normalize("NFKD", filename.translate(_ASCII_PUNCTUATION))
    value = value.encode("ascii", "ignore").decode()
    value = re.sub(r'["\\\x00-\x1f\x7f]', "", value)
    value = re.sub(r"\s+", " ", value).strip().rstrip(".")
    # A name made only of dropped characters leaves just ".pdf" behind.
    stem = value.rsplit(".", 1)[0]
    return value if stem.strip(". _-") else fallback
