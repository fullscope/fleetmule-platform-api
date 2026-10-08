"""Which stored object a carrier may point a record at."""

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
