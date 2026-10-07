"""Which stored object a carrier may point a record at."""

from __future__ import annotations


def is_carrier_s3_key(s3_key: str | None, client_id: int) -> bool:
    """Whether *s3_key* lies under carrier *client_id*'s own upload prefix.

    A route that records a file takes its ``s3_key`` from the client, and the
    download routes presign whatever key the row holds. So a key another
    carrier uploaded under, recorded here, is a read of that carrier's file.
    Every presign that issues a key for a carrier's documents, incidents or
    claims issues it under ``clients/{client_id}/``.
    """
    if not s3_key or ".." in s3_key or "\x00" in s3_key:
        return False
    return s3_key.startswith(f"clients/{client_id}/")
