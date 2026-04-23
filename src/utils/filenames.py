"""Filename sanitization utilities for file uploads."""

import os
import re
import unicodedata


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

    return filename if filename else fallback
