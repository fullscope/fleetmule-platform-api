"""Which S3 keys a carrier may reference.

Every carrier's files live in one bucket, and a presigned URL is issued for
whatever key it is handed, so a key taken from a request body is a request for
any object in the bucket.

- Document files and claim-event attachments are recorded only under the
  carrier's upload prefix (:func:`is_carrier_s3_key`), and a stored document
  file is served only from a prefix the server files documents under, or from
  an eSign agreement the carrier owns (:func:`may_download_document_key`).
- The e-sign pdf-pages and overlay routes hold a body key to
  :func:`carrier_key_prefixes` (``overlay_ai_jobs.validate_s3_key``). The
  staff-only global-template routes take one with no carrier to hold it to.
- Rows stored before those checks can still hold a foreign key, so readers of
  tables that server-side writers also fill refuse a key that provably names
  another carrier (:func:`names_other_carrier`). The binder PDF render, which
  fleetmule-core composes, does not yet.
"""

from __future__ import annotations

import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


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


_AGREEMENT_KEY = re.compile(r"^esign/agreements/([0-9a-fA-F-]{36})/[^/]+$")


def is_server_filed_document_key(s3_key: str | None, client_id: int) -> bool:
    """Whether *s3_key* is a carrier-scoped key the server files documents under.

    Besides the upload prefix (``clients/{id}/``), the server itself writes
    ``EntityDocumentFile`` rows under ``documents/generated/{id}/`` (documents
    generated from a template) and ``permits/{id}/`` (permit documents). eSign
    agreement artifacts (``esign/agreements/{uuid}/``) carry no carrier id in
    the key; see :func:`is_agreement_key_of_carrier`.
    """
    if is_carrier_s3_key(s3_key, client_id):
        return True
    if not s3_key or ".." in s3_key or "\x00" in s3_key:
        return False
    return s3_key.startswith(
        (f"documents/generated/{client_id}/", f"permits/{client_id}/")
    )


async def is_agreement_key_of_carrier(
    db: AsyncSession, s3_key: str | None, client_id: int
) -> bool:
    """Whether *s3_key* is a file of an eSign agreement owned by *client_id*.

    Signed and final agreements linked to a driver or carrier are filed with
    the artifact's own key, ``esign/agreements/{agreement uuid}/<file>``, so
    the owner is the agreement's ``client_id``, not the key.
    """
    from fleetmule_core.models.esign import EsignAgreement

    match = _AGREEMENT_KEY.match(s3_key or "")
    if match is None:
        return False
    try:
        agreement_uuid = UUID(match.group(1))
    except ValueError:
        return False
    result = await db.exec(
        select(EsignAgreement.id).where(
            EsignAgreement.uuid == agreement_uuid,
            EsignAgreement.client_id == client_id,
        )
    )
    return result.first() is not None


async def may_download_document_key(
    db: AsyncSession, s3_key: str | None, client_id: int
) -> bool:
    """Whether a stored document file's key may be presigned for *client_id*."""
    return is_server_filed_document_key(
        s3_key, client_id
    ) or await is_agreement_key_of_carrier(db, s3_key, client_id)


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
