"""Molly memory CRUD endpoints (user-scoped, no carrier context needed)."""

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, status
from fleetmule_core.models.user_memory import MemoryCategory
from fleetmule_core.services import memory_service

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.molly import UserMemoryCreate, UserMemoryRead

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.get("", response_model=list[UserMemoryRead])
async def list_memories(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """List all Molly memories for the current user."""
    logger.debug("molly_memories.list", user_id=current_user.id)
    return await memory_service.list_memories(db, current_user.id)


@router.post("", response_model=UserMemoryRead, status_code=status.HTTP_201_CREATED)
async def create_memory(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: UserMemoryCreate,
) -> Any:
    """Create a new Molly memory for the current user."""
    logger.debug("molly_memories.create", user_id=current_user.id)
    try:
        cat = MemoryCategory(body.category)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid category '{body.category}'. Must be one of: workflow, formatting, general",
        ) from exc
    memory = await memory_service.save_memory(db, current_user.id, body.content, cat)
    await db.commit()
    return memory


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    memory_id: int,
) -> None:
    """Delete a Molly memory (must belong to current user)."""
    logger.debug("molly_memories.delete", user_id=current_user.id, memory_id=memory_id)
    deleted = await memory_service.delete_memory(db, current_user.id, memory_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory not found",
        )
    await db.commit()
