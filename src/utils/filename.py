"""Filename sanitization for Content-Disposition headers."""


def sanitize_filename(name: str, fallback: str = "download") -> str:
    """Sanitize a filename for safe use in Content-Disposition headers.

    Strips path separators, quotes, and control characters to prevent
    header injection and path-traversal attacks. Returns *fallback* if
    the result is empty after sanitization.
    """
    name = name.replace("/", "_").replace("\\", "_").replace('"', "'")
    name = "".join(c for c in name if c.isprintable())
    return name.strip() or fallback
