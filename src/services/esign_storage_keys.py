"""Tenant checks for storage keys that e-sign templates and agreements carry.

A template stores a PDF ``s3_key`` and a list of ``attachments[].s3_key``. The
download, preview and signing paths turn those keys into presigned links or file
bytes, so a key naming another carrier's file must never be stored and never be
read back. The same rule runs when a key is written and again when it is read,
so a row that already holds a foreign key is refused too.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from urllib.parse import unquote

import structlog
from fastapi import HTTPException, status

from src.services.overlay_ai_jobs import tenant_prefixes_for_client

logger = structlog.get_logger()

#: Files of platform-owned (global) templates. A carrier copy of a global
#: template keeps this key, so it may be read, but it is never accepted as new
#: input on create or update.
GLOBAL_TEMPLATE_PREFIX = "esign/templates/global/"

INVALID_KEY_MESSAGE = "Invalid file reference. Upload the file for this company first."


def _is_well_formed(key: object) -> bool:
    """True for a plain relative key with no traversal, escapes or odd bytes."""
    if not isinstance(key, str) or not key or len(key) > 1024:
        return False
    if key.startswith("/") or "\\" in key or "%" in key:
        return False
    if unquote(key) != key:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        return False
    segments = key.split("/")
    return all(seg not in ("", ".", "..") and ".." not in seg for seg in segments)


def own_prefixes(client_id: int) -> tuple[str, ...]:
    return tenant_prefixes_for_client(client_id)


def is_own_key(key: object, client_id: int) -> bool:
    """True when *key* is well formed and inside one of the carrier's prefixes."""
    return _is_well_formed(key) and str(key).startswith(own_prefixes(client_id))


def is_readable_key(key: object, client_id: int | None) -> bool:
    """Read-time rule: the carrier's own files, or a global template's file."""
    if not _is_well_formed(key):
        return False
    text = str(key)
    if text.startswith(GLOBAL_TEMPLATE_PREFIX):
        return True
    return client_id is not None and text.startswith(own_prefixes(client_id))


def require_own_key(
    key: str | None,
    client_id: int,
    *,
    unchanged_from: Iterable[str | None] = (),
) -> None:
    """Raise a 400 unless *key* is one of the carrier's own files.

    ``unchanged_from`` lists keys the row already holds: re-sending one of those
    unchanged is accepted when it is still readable (a template imported from the
    global library keeps its global key). The message never says whether the key
    exists or whose it is.
    """
    if key is None:
        return
    if is_own_key(key, client_id):
        return
    if key in set(unchanged_from) and is_readable_key(key, client_id):
        return
    logger.warning("esign_s3_key_rejected", client_id=client_id)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST, detail=INVALID_KEY_MESSAGE
    )


def attachment_keys(attachments: Iterable[Any] | None) -> list[str | None]:
    """The ``s3_key`` of each attachment, given as models or plain dicts."""
    keys: list[str | None] = []
    for att in attachments or []:
        keys.append(att.get("s3_key") if isinstance(att, dict) else att.s3_key)
    return keys


def require_own_template_keys(
    client_id: int,
    *,
    s3_key: str | None,
    attachments: Iterable[Any] | None,
    existing_s3_key: str | None = None,
    existing_attachments: Iterable[Any] | None = None,
) -> None:
    """Validate a template's PDF key and every attachment key (create / update)."""
    require_own_key(s3_key, client_id, unchanged_from=(existing_s3_key,))
    existing = attachment_keys(existing_attachments)
    for key in attachment_keys(attachments):
        require_own_key(key, client_id, unchanged_from=existing)


def safe_template_key(template: Any) -> str | None:
    """The template's PDF key, or None (logged) when it is not readable."""
    key = getattr(template, "s3_key", None)
    if not key:
        return None
    if is_readable_key(key, getattr(template, "client_id", None)):
        return key
    logger.warning(
        "esign_template_foreign_s3_key_refused",
        template_id=getattr(template, "id", None),
        client_id=getattr(template, "client_id", None),
    )
    return None


#: Consent documents the PEV flow writes itself onto an agreement.
PEV_CONSENT_PREFIX = "pev/consent-docs/"


def is_readable_agreement_attachment(key: object, client_id: int | None) -> bool:
    """Read-time rule for an agreement's attachment (own file or a PEV consent)."""
    if not _is_well_formed(key):
        return False
    if str(key).startswith(PEV_CONSENT_PREFIX):
        return True
    return client_id is not None and is_own_key(key, client_id)


def safe_attachments(
    attachments: Iterable[Any] | None, client_id: int | None, *, source: str
) -> list[dict]:
    """The attachment dicts whose key the carrier owns; others are skipped, logged."""
    kept: list[dict] = []
    for att in attachments or []:
        key = att.get("s3_key") if isinstance(att, dict) else None
        if key and client_id is not None and is_own_key(key, client_id):
            kept.append(att)
            continue
        logger.warning(
            "esign_attachment_foreign_s3_key_skipped",
            client_id=client_id,
            source=source,
        )
    return kept


class TemplateFileCopyError(Exception):
    """The template's file could not be copied into the destination carrier."""


def copy_template_file_for_carrier(
    s3_service: Any,
    source_key: str | None,
    *,
    source_client_id: int | None,
    dest_client_id: int,
) -> str | None:
    """The key a copied template should store for *dest_client_id*.

    A file the destination carrier already owns is reused. A global template's
    file, or any other readable one, is copied server-side into
    ``esign/attachments/{dest}/{uuid}-{name}`` so the new template never points
    at a file outside its own company. The source object is left untouched.
    """
    if not source_key:
        return source_key
    if is_own_key(source_key, dest_client_id):
        return source_key
    if not is_readable_key(source_key, source_client_id):
        logger.warning("esign_template_copy_source_key_refused", dest=dest_client_id)
        raise TemplateFileCopyError("source file is not readable")
    from uuid import uuid4

    from src.utils.filenames import sanitize_filename

    name = sanitize_filename(source_key.rsplit("/", 1)[-1] or "template.pdf")
    new_key = f"esign/attachments/{dest_client_id}/{uuid4()}-{name}"
    if not s3_service.copy_object(source_key, new_key):
        raise TemplateFileCopyError("copy failed")
    return new_key
