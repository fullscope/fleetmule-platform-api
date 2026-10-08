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


# Global eSign templates are shared with every carrier by design.
ESIGN_GLOBAL_TEMPLATE_PREFIX = "esign/templates/global/"


def is_esign_template_key(s3_key: str | None, client_id: int) -> bool:
    """Whether carrier *client_id* may point an eSign template at *s3_key*.

    Its own upload prefixes (the ones the overlay and page-edit routes already
    check against) or a global template. Template keys and template attachment
    keys come from the client, and the download route and the public signing
    page presign them (ENG-1041).
    """
    from src.services.overlay_ai_jobs import tenant_prefixes_for_client

    if not s3_key or ".." in s3_key or "\x00" in s3_key:
        return False
    return s3_key.startswith(
        (*tenant_prefixes_for_client(client_id), ESIGN_GLOBAL_TEMPLATE_PREFIX)
    )
