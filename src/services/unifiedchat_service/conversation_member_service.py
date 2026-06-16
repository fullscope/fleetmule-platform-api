"""Conversation membership service.

Members of a conversation are the staff users actively working it. A user
becomes a member implicitly (by sending a message, answering an inbound call,
or sending in a Telegram group) or explicitly (via the member-management
endpoints). Membership lives in the dedicated ``uc_conversation_members``
table; its unique (conversation_id, user_id) constraint guarantees a
conversation can never have a duplicate member.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.uc_conversation_member import UcConversationMember
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger(__name__)


async def _find_member(
    db: AsyncSession, conversation_id: int, user_id: int
) -> UcConversationMember | None:
    result = await db.exec(
        select(UcConversationMember).where(
            UcConversationMember.conversation_id == conversation_id,
            UcConversationMember.user_id == user_id,
        )
    )
    return result.one_or_none()


async def add_member(
    db: AsyncSession,
    conversation_id: int,
    user_id: int,
) -> UcConversationMember:
    """Assign *user_id* as a member of *conversation_id* (idempotent).

    Returns the existing membership row when the user is already a member.
    Duplicate prevention is two-layered: an existence check covers the common
    case, and the unique (conversation_id, user_id) constraint blocks a
    concurrent insert — if that race fires, the resulting IntegrityError is
    caught and the existing row returned, so a conversation never ends up with
    a duplicate member.
    """
    existing = await _find_member(db, conversation_id, user_id)
    if existing is not None:
        return existing

    member = UcConversationMember(conversation_id=conversation_id, user_id=user_id)
    try:
        await member.save(db)
    except IntegrityError:
        # A concurrent request inserted the same (conversation_id, user_id)
        # between our check and commit; the unique constraint rejected the
        # duplicate. Recover the session and return the row that won the race.
        await db.rollback()
        existing = await _find_member(db, conversation_id, user_id)
        if existing is not None:
            return existing
        raise

    logger.info(
        "conversation_member_added",
        conversation_id=conversation_id,
        user_id=user_id,
    )
    return member


async def remove_member(
    db: AsyncSession,
    conversation_id: int,
    user_id: int,
) -> bool:
    """Remove *user_id* from *conversation_id*'s members.

    Returns ``True`` when a member was actually removed.
    """
    member = await _find_member(db, conversation_id, user_id)
    if member is None:
        return False

    await member.delete(db)
    logger.info(
        "conversation_member_removed",
        conversation_id=conversation_id,
        user_id=user_id,
    )
    return True


async def list_member_user_ids(
    db: AsyncSession,
    conversation_id: int,
) -> list[int]:
    """Return the user ids assigned as members of *conversation_id*."""
    result = await db.exec(
        select(UcConversationMember.user_id)
        .where(UcConversationMember.conversation_id == conversation_id)
        .order_by(UcConversationMember.created_at)
    )
    return list(result.all())


async def list_members_for_conversations(
    db: AsyncSession,
    conversation_ids: list[int],
) -> dict[int, list[int]]:
    """Return ``{conversation_id: [user_id, ...]}`` for the given conversations.

    Members are ordered by assignment time (oldest first). Conversations with
    no members are omitted from the mapping.
    """
    if not conversation_ids:
        return {}

    result = await db.exec(
        select(
            UcConversationMember.conversation_id,
            UcConversationMember.user_id,
        )
        .where(UcConversationMember.conversation_id.in_(conversation_ids))
        .order_by(UcConversationMember.created_at)
    )
    members: dict[int, list[int]] = {}
    for conversation_id, user_id in result.all():
        members.setdefault(conversation_id, []).append(user_id)
    return members
