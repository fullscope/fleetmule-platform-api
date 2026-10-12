"""Web-chat file offers — the surface half of ``attached_file_resolver``.

An agent tool that sends a file never receives bytes.  The model is shown a
*reference* and passes it back, and the surface resolves that reference to
bytes on its own — so a file's contents never enter the model's context, and a
model cannot invent a file that was never attached.  Telegram issues a
``file_id`` for this and resolves it through ``bot.get_file``.  Web chat issued
nothing, which is why every file-carrying tool was hidden here
(``build_file_upload_tools`` filters on the resolver being set) and why the one
route that took base64 in a JSON body could not be called either: a model shown
an image cannot type its base64 back.

This module gives web chat the same two halves:

* ``build_chat_file_offers`` decodes each attachment and mints a reference for
  it (no I/O); ``fleetmule_agents`` renders the reference into the prompt as the
  ``[File attached: ...]`` note when it prepares the turn's files, and
  ``store_chat_file_offers`` puts the bytes in S3 for later turns.
* ``resolve_reference`` resolves a reference the model hands back, bounded to
  the conversation it was offered in (``WebSurface.resolve_attachment``).

Storage is S3 rather than memory because the rule the orchestrator follows is
that a file may be acted on in a *later* turn ("a file with NO instruction is
not a request to act… act only once the user asks, in this message or a later
one"), and a later turn is a different request — possibly on a different
worker.  An in-memory map would satisfy the tool call that happens in the same
turn and silently fail the one the prompt actually describes.

A conversation with no carrier scope (``client_id is None``) gets references
that live only for the turn: the S3 layout is tenant-prefixed, and every tool
that could file the document needs a client scope anyway, so there is nothing
a durable reference would enable there.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID

import structlog
from fleetmule_core.db.session import AsyncSessionPool
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.chat import ChatMessage
from sqlmodel import select

from src.settings.chat import CHAT_MAX_FILE_BYTES
from src.utils.filenames import (
    resolve_content_type,
    sanitize_filename,
    storage_headers,
)

logger = structlog.get_logger(__name__)

#: What one attachment may weigh.  Matches the document endpoints' own ceiling
#: (25 MB) rather than the extraction cap, which bounds a different thing: how
#: much text this process will read out of a file, not how big a file the
#: platform will store.
_MAX_OFFER_BYTES = CHAT_MAX_FILE_BYTES

#: How far back a reference resolves.  A file that has scrolled out of the
#: model's history is one it cannot cite either, so this bounds the lookup to
#: roughly what the model can still see rather than to the whole conversation.
_LOOKUP_MESSAGE_LIMIT = 100


@dataclass(frozen=True)
class ChatFileOffer:
    """One attachment, as offered to the model and resolvable afterwards."""

    reference: str
    filename: str
    mime: str
    #: Where the bytes live for a later turn. ``None`` on a conversation with
    #: no carrier scope — the reference then resolves only within its own turn.
    s3_key: str | None
    #: The bytes as they arrived, kept for the turn that carried them so the
    #: common case (attach a file, act on it now) costs no S3 round trip.
    content: bytes


def decode_data_url(url: str) -> bytes | None:
    """Bytes behind a base64 ``data:`` URL, or ``None`` if it is not one.

    HTTP(S) attachment URLs are not fetched: an upload tool acting on one would
    make the server fetch a URL chosen by whoever composed the message, and the
    browser sends data URLs for everything a user picks from their machine.
    """
    if not url.startswith("data:") or ";base64," not in url:
        return None
    _, encoded = url.split(";base64,", 1)
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None


def build_chat_file_offers(
    files: list[Any],
    *,
    client_id: int | None,
    conversation_id: UUID,
) -> list[ChatFileOffer | None]:
    """Decode each attachment and mint the reference the model will be shown.

    No I/O. Returns a list positionally aligned with *files* -- ``None`` for
    anything that cannot be offered (an HTTP URL, an undecodable data URL, a
    file over the ceiling), so the caller can keep index correspondence with the
    persisted ``attachments`` column.
    """
    prepared: list[ChatFileOffer | None] = []
    for part in files:
        raw = decode_data_url(getattr(part, "url", "") or "")
        if raw is None or not raw:
            prepared.append(None)
            continue
        if len(raw) > _MAX_OFFER_BYTES:
            logger.info(
                "chat_attachment_offer_too_large",
                conversation_id=str(conversation_id),
                size_bytes=len(raw),
            )
            prepared.append(None)
            continue

        filename = sanitize_filename(getattr(part, "filename", None) or "file")
        mime = resolve_content_type(
            raw,
            getattr(part, "mediaType", None) or "application/octet-stream",
            filename,
        )
        reference = f"web-{uuid.uuid4().hex}"
        s3_key = (
            f"clients/{client_id}/chat-uploads/{conversation_id}/{reference}/{filename}"
            if client_id is not None
            else None
        )
        prepared.append(
            ChatFileOffer(
                reference=reference,
                filename=filename,
                mime=mime,
                s3_key=s3_key,
                content=raw,
            )
        )
    return prepared


async def store_chat_file_offers(
    prepared: list[ChatFileOffer | None], *, conversation_id: UUID
) -> list[ChatFileOffer | None]:
    """Put each offer's bytes in S3 so a later turn can resolve its reference.

    A storage failure yields an offer whose ``s3_key`` is ``None`` rather than
    no offer at all: the file is still usable this turn, which is the turn the
    user is actually in. The puts run together.
    """
    stored = await asyncio.gather(
        *(
            _store(offer, conversation_id=conversation_id)
            for offer in prepared
            if offer is not None and offer.s3_key is not None
        )
    )
    failed = {key for key, ok in stored if not ok}
    if not failed:
        return prepared
    # A key that did not land must not be remembered as one that did: a later
    # turn would resolve it, get nothing back, and the tool would report the
    # upload as failed rather than asking for the file again.
    return [
        replace(offer, s3_key=None)
        if offer is not None and offer.s3_key in failed
        else offer
        for offer in prepared
    ]


async def persist_chat_file_offers(
    offers: list[ChatFileOffer | None],
    *,
    conversation_id: UUID,
    user_message_id: UUID,
) -> None:
    """Store the offers' bytes and put their references on the user's row.

    The stream's ``before_turn`` step, after the user's row is written (it is
    merged onto that row). Best-effort: it catches and logs its own errors,
    because a raise from ``before_turn`` would fail the whole turn. Own session.
    """
    from fleetmule_core.services.chat.chat_service import (  # noqa: PLC0415
        ChatService,
    )

    try:
        stored = await store_chat_file_offers(offers, conversation_id=conversation_id)
        async with AsyncSessionPool() as db:
            await ChatService().merge_attachment_metadata(
                db,
                user_message_id,
                [
                    {
                        "reference": o.reference,
                        "s3_key": o.s3_key,
                        # Under their own keys: ``filename`` and ``mediaType``
                        # are what the browser renders the chip from.
                        "stored_filename": o.filename,
                        "stored_mime": o.mime,
                    }
                    if o is not None
                    else None
                    for o in stored
                ],
            )
    except Exception:
        logger.warning(
            "chat_persist_file_offers_failed",
            conversation_id=str(conversation_id),
            exc_info=True,
        )


async def _store(offer: ChatFileOffer, *, conversation_id: UUID) -> tuple[str, bool]:
    """Put one offer's bytes, reporting rather than raising on failure."""
    key = offer.s3_key
    if key is None:  # pragma: no cover — the caller filters these out
        return "", False
    storage_type, storage_disposition = storage_headers(offer.mime)
    try:
        ok = await _upload(offer.content, key, storage_type, storage_disposition)
    except Exception:
        logger.warning(
            "chat_attachment_store_failed",
            conversation_id=str(conversation_id),
            exc_info=True,
        )
        ok = False
    return key, ok


async def _upload(raw: bytes, key: str, content_type: str, disposition: str) -> bool:
    """Put one object, off the event loop (boto3 is synchronous)."""
    return bool(
        await asyncio.to_thread(
            get_s3_service().upload_file, raw, key, content_type, disposition
        )
    )


#: The ``file_id`` value wherever it sits in a reference the model hands back.
#: A reference is ``web-`` and hex, so nothing it contains ends the match early.
_REFERENCE_FILE_ID = re.compile(r"file_id=(?P<file_id>[^,\]\s]+)")


def _reference_file_id(reference: str) -> str:
    """Reduce a reference the model passed back to the bare ``file_id``.

    The tools ask for the reference "copied exactly from the attachment note",
    and the model copies the note: production has sent the whole
    ``[File attached: file_id=…, filename=…, mime_type=…]`` block where the
    reference alone was wanted. That names exactly one reference, so it is
    read out here rather than refused; what follows still resolves only a
    reference this conversation offered, however it was spelled.
    """
    match = _REFERENCE_FILE_ID.search(reference)
    if match:
        return match.group("file_id")
    return reference.strip()


async def resolve_reference(
    reference: str,
    *,
    conversation_id: UUID,
    in_turn: Mapping[str, ChatFileOffer],
) -> tuple[bytes, str, str] | None:
    """Resolve a reference the model hands back to ``(bytes, name, mime)``.

    Bounded to this conversation, which is the whole of the containment: a
    reference is a capability -- whatever it names can be filed under the active
    carrier -- and the model can pass back any string it has seen, including one
    that arrived inside an email an inbox tool returned.  Resolving only what
    *this* conversation was offered turns "the model only cites files from the
    chat in hand" from an assumption into a check.

    Returns ``None`` for anything it cannot deliver whole; the calling tool
    turns that into a "send it again" rather than filing a record with nothing
    attached.
    """
    reference = _reference_file_id(reference)
    offer = in_turn.get(reference)
    if offer is not None:
        return offer.content, offer.filename, offer.mime

    stored = await _lookup_earlier_turn(reference, conversation_id)
    if stored is None:
        # Never log the reference: it resolves to the file, and a log line
        # is read by more people than the conversation is.
        logger.warning(
            "chat_attachment_reference_not_offered",
            conversation_id=str(conversation_id),
            reference_len=len(reference),
        )
        return None

    s3_key, filename, mime = stored
    try:
        content = await get_s3_service().download_object(s3_key)
    except Exception:
        logger.warning(
            "chat_attachment_download_failed",
            conversation_id=str(conversation_id),
            exc_info=True,
        )
        return None
    if not content:
        return None
    return content, filename, mime


async def _lookup_earlier_turn(
    reference: str, conversation_id: UUID
) -> tuple[str, str, str] | None:
    """Find a reference offered on an earlier turn of this conversation.

    Opens its own session: this runs inside a tool call, not through FastAPI's
    dependency layer, and the request's session is already in use by the
    streaming producer that called the agent.
    """
    try:
        async with AsyncSessionPool() as db:
            rows = await db.execute(
                select(ChatMessage)
                .where(ChatMessage.conversation_id == conversation_id)
                .where(ChatMessage.role == "user")
                .order_by(ChatMessage.created_at.desc())  # type: ignore[attr-defined]
                .limit(_LOOKUP_MESSAGE_LIMIT)
            )
            for message in rows.scalars().all():
                for attachment in message.attachments or []:
                    if not isinstance(attachment, dict):
                        continue
                    if attachment.get("reference") != reference:
                        continue
                    s3_key = attachment.get("s3_key")
                    if not s3_key:
                        return None
                    return (
                        s3_key,
                        attachment.get("stored_filename")
                        or attachment.get("filename")
                        or "file",
                        attachment.get("stored_mime")
                        or attachment.get("mediaType")
                        or "application/octet-stream",
                    )
    except Exception:
        logger.warning(
            "chat_attachment_lookup_failed",
            conversation_id=str(conversation_id),
            exc_info=True,
        )
    return None
