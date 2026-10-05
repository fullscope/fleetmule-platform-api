"""Which S3 keys a carrier may reference.

Every carrier's files live in one bucket, and a presigned URL is issued for
whatever key it is handed, so a key taken from a request body is a request for
any object in the bucket. Every carrier route that takes a key from a body
holds it to :func:`carrier_key_prefixes` before storing it — most through
:func:`require_carrier_key`, the e-sign pdf-pages and overlay routes through
``overlay_ai_jobs.validate_s3_key``. The staff-only global-template routes take
one with no carrier to hold it to.

Rows stored before those checks can still hold a foreign key, so the readers
that hand a file to a caller — document and template downloads, claim-event
attachments, public signing, binder files, the Telegram share and the carrier
export — check again on read. The binder PDF render, which fleetmule-core
composes, does not yet.
"""

import re

from fastapi import HTTPException, status

#: Shared platform content any carrier may point at: global e-sign templates,
#: which a carrier template keeps referencing after it is copied from one.
GLOBAL_TEMPLATE_PREFIX = "esign/templates/global/"


def carrier_key_prefixes(carrier_id: int) -> tuple[str, ...]:
    """Key prefixes under which this carrier's uploads are written."""
    return (
        f"clients/{carrier_id}/",
        f"esign/{carrier_id}/",
        f"esign/attachments/{carrier_id}/",
    )


def is_carrier_key(
    key: str | None, carrier_id: int, *, shared: tuple[str, ...] = ()
) -> bool:
    """Whether ``key`` names an object this carrier may reference.

    ``shared`` admits extra platform-wide prefixes for the one route that
    needs them. A ``..`` path segment is refused outright: S3 does not
    normalise it, but anything that resolves the key as a path would.
    """
    if not key or ".." in key.split("/"):
        return False
    return key.startswith(carrier_key_prefixes(carrier_id) + shared)


#: Key layouts that carry the owning carrier's id as their second segment —
#: every server-side writer's, not only the upload endpoints'.
_CARRIER_SCOPED_KEY = re.compile(
    r"^(?:clients|esign/attachments|esign|permits|documents/generated)/(\d+)/"
)


def names_other_carrier(key: str | None, carrier_id: int) -> bool:
    """Whether ``key`` sits under a different carrier's id.

    The read-time check for tables that server-side writers also fill, under
    layouts this module does not own (``esign/agreements/{uuid}/…``,
    ``pev/consent-docs/{driver_id}/…``): an allowlist there would hide real
    files, so a stored key is refused only when it provably names another
    carrier. Writes from a request body use :func:`require_carrier_key`.
    """
    if not key:
        return False
    if ".." in key.split("/"):
        return True
    match = _CARRIER_SCOPED_KEY.match(key)
    return match is not None and int(match.group(1)) != carrier_id


def require_carrier_key(
    key: str | None, carrier_id: int, *, shared: tuple[str, ...] = ()
) -> None:
    """422 unless ``key`` is empty or names an object this carrier may reference."""
    if key is None:
        return
    if not is_carrier_key(key, carrier_id, shared=shared):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "s3_key must be a key returned by this carrier's upload "
                "endpoint for this record"
            ),
        )
