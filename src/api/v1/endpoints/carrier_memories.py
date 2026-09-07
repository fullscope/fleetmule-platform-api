"""Carrier memory CRUD endpoints (Molly-Carrier knowledge, carrier-scoped).

Unlike the user-scoped ``molly_memories`` router, these are nested under a
carrier and gated by carrier-tier permissions: ``memory.view`` to read,
``memory.manage`` to create/edit/delete. Rows created here are ``source=human``;
the passive UnifiedChat capture path writes ``source=ai_agent`` rows.
"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.carrier_memory import CarrierMemory, CarrierMemoryCategory
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from fleetmule_core.services import carrier_memory_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.molly import (
    CarrierMemoryCreate,
    CarrierMemoryPage,
    CarrierMemoryRead,
    CarrierMemorySourceConversation,
    CarrierMemoryUpdate,
)

logger = structlog.get_logger(__name__)

router = APIRouter()

_VALID_CATEGORIES = "operations, personnel, business, compliance, general"


async def _load_source_conversations(
    db: AsyncSession,
    client_id: int,
    conversation_ids: set[int],
) -> dict[int, CarrierMemorySourceConversation]:
    """Return {conversation_id: provenance} for the page's captured facts.

    Two queries regardless of page size — the thread with its contact, then the
    channel of each thread's latest message (the same ``max(id)`` probe the
    inbox list uses for its preview). Scoped to *client_id* so a conversation
    that has since been re-homed to another carrier drops out rather than
    leaking that carrier's contact details.
    """
    if not conversation_ids:
        return {}

    stmt = (
        select(
            UcConversation.id,
            UcConversation.telegram_chat_type,
            UcConversation.telegram_chat_title,
            UcContact.email,
            UcContact.phone_number,
            UcContact.telegram_username,
            UcContact.telegram_id,
        )
        .join(UcContact, UcContact.id == UcConversation.contact_id, isouter=True)
        .where(
            UcConversation.id.in_(conversation_ids),
            UcConversation.carrier_id == client_id,
        )
    )
    rows = (await db.exec(stmt)).all()
    if not rows:
        return {}

    found_ids = [row.id for row in rows]

    # Channel of the newest message per conversation.
    latest_sub = (
        select(
            UcMessage.conversation_id,
            sa.func.max(UcMessage.id).label("max_id"),
        )
        .where(UcMessage.conversation_id.in_(found_ids))
        .group_by(UcMessage.conversation_id)
        .subquery()
    )
    channel_rows = (
        await db.exec(
            select(UcMessage.conversation_id, UcMessage.channel_type).join(
                latest_sub,
                sa.and_(
                    UcMessage.conversation_id == latest_sub.c.conversation_id,
                    UcMessage.id == latest_sub.c.max_id,
                ),
            )
        )
    ).all()
    channels = {row.conversation_id: row.channel_type for row in channel_rows}

    result: dict[int, CarrierMemorySourceConversation] = {}
    for row in rows:
        channel = channels.get(row.id)
        result[row.id] = CarrierMemorySourceConversation(
            id=row.id,
            channel=channel,
            contact_address=_contact_address(row, channel),
        )
    return result


def _contact_address(row: Any, channel: str | None) -> str | None:
    """The contact's address on *channel* — what the UI puts in the badge.

    Keyed off the channel rather than "first non-empty field" so an SMS thread
    never labels itself with the contact's email. A Telegram group is named by
    its chat title, since the thread is the group, not one person.
    """
    if channel == ChannelType.email:
        return row.email
    if channel in (ChannelType.sms, ChannelType.phone_call):
        return row.phone_number
    if channel == ChannelType.telegram:
        if row.telegram_chat_type in ("group", "supergroup"):
            return row.telegram_chat_title
        return f"@{row.telegram_username}" if row.telegram_username else row.telegram_id
    # No messages on the thread yet, so no channel to key off — fall back to
    # whatever identifies the contact.
    return row.email or row.phone_number


async def _with_source(
    db: AsyncSession,
    client_id: int,
    rows: Sequence[CarrierMemory],
) -> list[CarrierMemoryRead]:
    """Serialize memories, hydrating the origin thread on AI-captured ones."""
    convos = await _load_source_conversations(
        db,
        client_id,
        {r.source_conversation_id for r in rows if r.source_conversation_id},
    )
    out: list[CarrierMemoryRead] = []
    for row in rows:
        item = CarrierMemoryRead.model_validate(row, from_attributes=True)
        if row.source_conversation_id is not None:
            item.source_conversation = convos.get(row.source_conversation_id)
        out.append(item)
    return out


def _parse_category(value: str) -> CarrierMemoryCategory:
    try:
        return CarrierMemoryCategory(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid category '{value}'. Must be one of: {_VALID_CATEGORIES}",
        ) from exc


@router.get(
    "",
    response_model=CarrierMemoryPage,
    dependencies=[Depends(require_carrier_permission("memory.view"))],
)
async def list_carrier_memories(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    q: str | None = Query(
        None,
        max_length=200,
        description=(
            "Search query over fact content. Omit to list all facts "
            "(newest first); provide to get only the relevant ones."
        ),
    ),
    category: str | None = Query(
        None,
        description=f"Filter to a single bucket. One of: {_VALID_CATEGORIES}.",
    ),
    limit: int = Query(30, ge=1, le=100, description="Max facts per page."),
    offset: int = Query(0, ge=0, description="Rows to skip (pagination)."),
) -> Any:
    """List or search Molly's captured knowledge about this carrier (paginated).

    Without ``q`` the carrier's facts are returned newest-first. With ``q`` the
    result is a relevance-ranked full-text search (PostgreSQL) / substring match
    (SQLite) — only the matching facts, so the list stays usable as a carrier
    accumulates many. ``category`` narrows either mode to one bucket.

    Paginated via ``limit``/``offset``. ``has_more`` is computed from a
    ``limit + 1`` probe, so no separate COUNT query is needed.
    """
    cat = _parse_category(category) if category else None
    # Over-fetch one row to detect whether a further page exists.
    probe = limit + 1
    if q and q.strip():
        logger.debug("carrier_memories.search", client_id=client.id, category=category)
        rows = await carrier_memory_service.search_carrier_memories(
            db, client.id, q, limit=probe, offset=offset, category=cat
        )
    else:
        logger.debug("carrier_memories.list", client_id=client.id, category=category)
        rows = await carrier_memory_service.list_carrier_memories(
            db, client.id, limit=probe, offset=offset, category=cat
        )
    has_more = len(rows) > limit
    return {
        "items": await _with_source(db, client.id, rows[:limit]),
        "limit": limit,
        "offset": offset,
        "has_more": has_more,
    }


@router.post(
    "",
    response_model=CarrierMemoryRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("memory.manage"))],
)
async def create_carrier_memory(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: CarrierMemoryCreate,
) -> Any:
    """Add a durable knowledge fact about this carrier (source=human)."""
    logger.debug("carrier_memories.create", client_id=client.id)
    cat = _parse_category(body.category)
    memory = await carrier_memory_service.save_carrier_memory(
        db, client.id, body.content, cat
    )
    await db.commit()
    return CarrierMemoryRead.model_validate(memory, from_attributes=True)


@router.patch(
    "/{memory_id}",
    response_model=CarrierMemoryRead,
    dependencies=[Depends(require_carrier_permission("memory.manage"))],
)
async def update_carrier_memory(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    memory_id: int,
    body: CarrierMemoryUpdate,
) -> Any:
    """Edit a carrier-knowledge fact's content and/or category."""
    logger.debug("carrier_memories.update", client_id=client.id, memory_id=memory_id)
    memory = await carrier_memory_service.get_carrier_memory(db, client.id, memory_id)
    if memory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Carrier knowledge not found",
        )
    data = body.model_dump(exclude_unset=True)
    if data.get("content") is not None:
        memory.content = data["content"]
    if data.get("category") is not None:
        memory.category = _parse_category(data["category"])
    db.add(memory)
    await db.commit()
    await db.refresh(memory)
    # An AI-captured fact keeps its origin thread through a human edit — hydrate
    # it so the row the UI swaps in still carries its source.
    return (await _with_source(db, client.id, [memory]))[0]


@router.delete(
    "/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("memory.manage"))],
)
async def delete_carrier_memory(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    memory_id: int,
) -> None:
    """Delete a carrier-knowledge fact (must belong to this carrier)."""
    logger.debug("carrier_memories.delete", client_id=client.id, memory_id=memory_id)
    deleted = await carrier_memory_service.delete_carrier_memory(
        db, client.id, memory_id
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Carrier knowledge not found",
        )
    await db.commit()
