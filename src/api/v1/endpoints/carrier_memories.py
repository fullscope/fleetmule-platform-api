"""Carrier memory CRUD endpoints (Molly-Carrier knowledge, carrier-scoped).

Unlike the user-scoped ``molly_memories`` router, these are nested under a
carrier and gated by carrier-tier permissions: ``memory.view`` to read,
``memory.manage`` to create/edit/delete. Rows created here are ``source=human``;
the passive UnifiedChat capture path writes ``source=ai_agent`` rows.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.carrier_memory import CarrierMemoryCategory
from fleetmule_core.services import carrier_memory_service

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.molly import (
    CarrierMemoryCreate,
    CarrierMemoryPage,
    CarrierMemoryRead,
    CarrierMemoryUpdate,
)

logger = structlog.get_logger(__name__)

router = APIRouter()

_VALID_CATEGORIES = "operations, personnel, business, compliance, general"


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
    # Return a dict; response_model=CarrierMemoryPage coerces the ORM rows into
    # CarrierMemoryRead the same way the list response_model already does.
    return {
        "items": rows[:limit],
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
    return memory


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
    return memory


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
