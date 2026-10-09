"""Fold one Inbox contact into another (``POST /contacts/{id}/merge``).

One unit of work: every write here is added or flushed, never committed, so
the route commits once and a failure anywhere rolls back with both contacts,
their conversations and their messages as they were.

The source contact and any conversation of its that is folded into one of the
target's are deleted, and the database cascades or nulls whatever still points
at them. So everything that refers to a contact or a conversation is moved
first: :data:`CONVERSATION_REFERENCES` and the tables handled by name below
are, between them, every foreign key onto ``uc_conversations.id``, and
``tests/integration/test_uc_contact_merge.py`` holds the two to the schema.
"""

from __future__ import annotations

import sqlalchemy as sa
import structlog
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    ClaimThreadLink,
    MessageClassification,
)
from fleetmule_core.models.carrier_memory import CarrierMemory
from fleetmule_core.models.chains_outreach import ChainsOutreach
from fleetmule_core.models.insurance_notification import InsuranceNotification
from fleetmule_core.models.pev import PevRequest
from fleetmule_core.models.task import Task
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_conversation_member import UcConversationMember
from fleetmule_core.models.uc_conversation_participant import UcConversationParticipant
from fleetmule_core.models.uc_message import UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)

#: Columns naming a conversation that simply follow it into the one it is
#: folded into. Messages, members, participants and claim links are moved by
#: name: each carries a uniqueness rule or more than the conversation id.
CONVERSATION_REFERENCES = (
    Task.source_conversation_id,
    MessageClassification.conversation_id,
    AutopilotActionEvent.conversation_id,
    CarrierMemory.source_conversation_id,
    InsuranceNotification.uc_conversation_id,
    PevRequest.uc_conversation_id,
    ChainsOutreach.uc_conversation_id,
)

_IDENTIFIERS = ("email", "phone_number", "telegram_id", "telegram_username", "name")


class ContactMergeRefused(Exception):
    """The two contacts cannot be one; nothing has been written."""


async def merge_contact_into(
    db: AsyncSession, *, target: UcContact, source: UcContact
) -> int | None:
    """Move everything of ``source`` onto ``target`` and delete ``source``.

    Returns the conversation the UI should open afterwards: the target-side
    conversation the last source conversation landed in, else any of the
    target's. Flushes; the caller commits.

    - Identifiers and name the target lacks are copied from the source, and so
      is the driver link. Two contacts linked to different drivers are two
      people: :class:`ContactMergeRefused`, before anything is written.
    - A source conversation in an inbox where the target has one is folded into
      it; otherwise into any target conversation, so the contact keeps a single
      thread; with none, it is handed to the target as it is. Folding moves its
      messages (onto the target conversation and its carrier), members, read
      state, assignee (when the target conversation has none), and every row
      in :data:`CONVERSATION_REFERENCES`, then deletes it. A moved message
      keeps its own inbox: that is the one that received it, whose provider
      credentials fetch its recording and whose id keys its redelivery check.
    - Every number and address the source was reached at stays reachable: each
      ``(inbox, source id)`` link moves to the target unless the target holds
      the same one, keeping when it was last used — the reply number is the
      most recently used one, and a merge uses none.
    - All the contacts' conversations, then both contacts, are locked first,
      in the order an inbound message takes them. An inbound message that
      reached its conversation first commits, and the merge then moves it with
      the rest. One arriving after the locks waits for the merge, then fails
      its foreign key on the deleted source or folded conversation and is
      retried, finding the source's link on the target. Unlocked, it could
      commit into a source conversation after its messages moved and be
      deleted with it.
    """
    if (
        target.driver_id is not None
        and source.driver_id is not None
        and target.driver_id != source.driver_id
    ):
        raise ContactMergeRefused("These contacts are linked to different drivers")

    target_id, source_id = target.id, source.id

    # Conversations before contacts: a message insert locks its conversation
    # (``MessageBuilder._lock_conversation``) and then share-locks its contact.
    # Taken the other way round, each side waits on the other.
    await db.exec(
        select(UcConversation.id)
        .where(UcConversation.contact_id.in_([target_id, source_id]))
        .order_by(UcConversation.id)
        .with_for_update()
    )
    await db.exec(
        select(UcContact.id)
        .where(UcContact.id.in_([target_id, source_id]))
        .order_by(UcContact.id)
        .with_for_update()
    )

    for field in _IDENTIFIERS:
        if not getattr(target, field) and getattr(source, field):
            setattr(target, field, getattr(source, field))
    if target.driver_id is None and source.driver_id is not None:
        target.driver_id = source.driver_id
        target.is_guest = False
    db.add(target)

    target_convs = await db.exec(
        select(UcConversation)
        .where(UcConversation.contact_id == target_id)
        .order_by(UcConversation.id)
    )
    by_inbox: dict[int, UcConversation] = {c.inbox_id: c for c in target_convs.all()}

    landing_id: int | None = None
    source_convs = await db.exec(
        select(UcConversation)
        .where(UcConversation.contact_id == source_id)
        .order_by(UcConversation.id)
    )
    for conversation in source_convs.all():
        into = by_inbox.get(conversation.inbox_id) or next(
            iter(by_inbox.values()), None
        )
        if into is None:
            conversation.contact_id = target_id
            conversation.carrier_id = target.carrier_id
            db.add(conversation)
            # Its messages keep the conversation's carrier, or a carrier's
            # Inbox lists a thread whose messages its scope cannot read.
            await _move_messages(db, conversation.id, conversation)
            by_inbox[conversation.inbox_id] = conversation
            landing_id = conversation.id
        else:
            await _fold_conversation(db, conversation, into)
            landing_id = into.id

    if landing_id is None and by_inbox:
        landing_id = next(iter(by_inbox.values())).id

    target_links = await db.exec(
        select(UcContactInbox).where(UcContactInbox.contact_id == target_id)
    )
    held = {(link.inbox_id, link.source_id) for link in target_links.all()}
    source_links = await db.exec(
        select(UcContactInbox).where(UcContactInbox.contact_id == source_id)
    )
    moving_links: list[UcContactInbox] = []
    for link in source_links.all():
        key = (link.inbox_id, link.source_id)
        if key in held:
            await db.delete(link)
        else:
            moving_links.append(link)
            held.add(key)
    if moving_links:
        # Set ``updated_at`` to itself, or its ``onupdate`` stamps every moved
        # link as just used and the merged-in number becomes the reply number.
        await db.execute(
            sa.update(UcContactInbox)
            .where(UcContactInbox.id.in_([link.id for link in moving_links]))
            .values(contact_id=target_id, updated_at=UcContactInbox.updated_at)
            .execution_options(synchronize_session=False)
        )
        for link in moving_links:
            db.expire(link)

    await db.execute(
        sa.update(UcMessage)
        .where(UcMessage.contact_id == source_id)
        .values(contact_id=target_id)
        .execution_options(synchronize_session=False)
    )
    await db.flush()

    # Everything that pointed at the source now points at the target; a plain
    # DELETE keeps the ORM from nulling relationships it never loaded.
    db.expunge(source)
    await db.execute(sa.delete(UcContact).where(UcContact.id == source_id))
    await db.flush()
    return landing_id


async def _move_messages(db: AsyncSession, from_id: int, into: UcConversation) -> None:
    # ``inbox_id`` stays: it names the inbox that carried the message, whose
    # credentials fetch a call's recording and which keys inbound dedupe.
    await db.execute(
        sa.update(UcMessage)
        .where(UcMessage.conversation_id == from_id)
        .values(conversation_id=into.id, carrier_id=into.carrier_id)
        .execution_options(synchronize_session=False)
    )


async def _fold_conversation(
    db: AsyncSession, conversation: UcConversation, into: UcConversation
) -> None:
    """Move what hangs off ``conversation`` onto ``into``, then delete it."""
    from_id, into_id = conversation.id, into.id

    await _move_messages(db, from_id, into)

    seen = await db.exec(
        select(UcConversationParticipant).where(
            UcConversationParticipant.conversation_id == into_id
        )
    )
    seen_by_user = {p.user_id: p for p in seen.all()}
    moving = await db.exec(
        select(UcConversationParticipant).where(
            UcConversationParticipant.conversation_id == from_id
        )
    )
    for participant in moving.all():
        kept = seen_by_user.get(participant.user_id)
        if kept is None:
            participant.conversation_id = into_id
            db.add(participant)
            seen_by_user[participant.user_id] = participant
            continue
        if participant.last_seen_at and (
            kept.last_seen_at is None or participant.last_seen_at > kept.last_seen_at
        ):
            kept.last_seen_at = participant.last_seen_at
            db.add(kept)
        await db.delete(participant)

    members = await db.exec(
        select(UcConversationMember.user_id).where(
            UcConversationMember.conversation_id == into_id
        )
    )
    member_ids = set(members.all())
    moving_members = await db.exec(
        select(UcConversationMember).where(
            UcConversationMember.conversation_id == from_id
        )
    )
    for member in moving_members.all():
        if member.user_id in member_ids:
            await db.delete(member)
        else:
            member.conversation_id = into_id
            db.add(member)
            member_ids.add(member.user_id)

    if into.assignee_id is None and conversation.assignee_id is not None:
        into.assignee_id = conversation.assignee_id
        db.add(into)

    for column in CONVERSATION_REFERENCES:
        await db.execute(
            sa.update(column.class_)
            .where(column == from_id)
            .values({column.key: into_id})
            .execution_options(synchronize_session=False)
        )
    # One link per claim and conversation: a claim both threads were bound to
    # keeps the target's link.
    await db.execute(
        sa.delete(ClaimThreadLink)
        .where(
            ClaimThreadLink.conversation_id == from_id,
            ClaimThreadLink.claim_id.in_(
                select(ClaimThreadLink.claim_id).where(
                    ClaimThreadLink.conversation_id == into_id
                )
            ),
        )
        .execution_options(synchronize_session=False)
    )
    await db.execute(
        sa.update(ClaimThreadLink)
        .where(ClaimThreadLink.conversation_id == from_id)
        .values(conversation_id=into_id)
        .execution_options(synchronize_session=False)
    )

    await db.flush()
    await db.delete(conversation)
    await db.flush()
    logger.info(
        "uc_conversation_folded",
        conversation_id=from_id,
        into_conversation_id=into_id,
    )
