"""Finish an inbound message once, whichever delivery reaches it.

An inbound message is committed before anything reacts to it, because what
reacts — the usage record, the events the Inbox and the AI listeners consume —
names the stored row. A worker that fails after that commit is retried, and
providers redeliver regardless, so the next delivery finds the message already
stored. Skipping it then leaves a message nobody was told about; processing it
again stores and bills it twice.

So a new message is created owing its remaining steps, under ``ingest_pending``
in its ``content_attributes``, and each step is crossed off in the commit that
performs it. Whichever delivery finds steps owed finishes them, under a row
lock so two deliveries never both do. The key is removed once nothing is owed,
and a row without it is finished — which is also how every row stored before
the key existed reads.

A provider that never delivers again — RingCentral SMS is handled inside its
webhook, and Celery gives up after its retries — would leave the steps owed
for good, so the marker also carries what the channel's own resume needs
(``resume``), and ``ingest_recovery`` finishes what is left from it. A message
nothing can finish has its key removed there unfinished (:func:`abandon_ingest`).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from fleetmule_core.models.uc_message import MessageType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType

PENDING_KEY = "ingest_pending"
_STEP_USAGE = "usage"
_STEP_EVENTS = "events"


@dataclass(frozen=True)
class IngestFacts:
    """What the first delivery knew that a later one cannot work out again."""

    conversation_created: bool
    #: The conversation's status before this message reopened it, if it did.
    reopened_from: str | None = None


def pending_attributes(facts: IngestFacts, *, resume: dict) -> dict:
    """``content_attributes`` entries a new inbound message is created with.

    ``resume`` is what ``ingest_recovery`` needs to finish the message without
    the delivery: its ``kind`` (the channel's service) and that service's
    arguments the stored row does not hold.
    """
    return {
        PENDING_KEY: {
            "steps": [_STEP_USAGE, _STEP_EVENTS],
            "conversation_created": facts.conversation_created,
            "reopened_from": facts.reopened_from,
            "resume": resume,
        }
    }


def resume_context(message: UcMessage) -> dict | None:
    """The ``resume`` entry of a message still owing steps, if it has one."""
    pending = _owed(message)
    resume = pending.get("resume") if pending is not None else None
    return resume if isinstance(resume, dict) else None


def owes_steps(message: UcMessage) -> bool:
    return bool((message.content_attributes or {}).get(PENDING_KEY))


async def _lock(db: AsyncSession, message_id: int) -> UcMessage | None:
    result = await db.exec(
        select(UcMessage)
        .where(UcMessage.id == message_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    return result.first()


def _owed(message: UcMessage) -> dict | None:
    pending = (message.content_attributes or {}).get(PENDING_KEY)
    return pending if isinstance(pending, dict) else None


def _cross_off(message: UcMessage, step: str) -> None:
    attrs = dict(message.content_attributes or {})
    pending = dict(attrs.get(PENDING_KEY) or {})
    steps = [s for s in pending.get("steps") or [] if s != step]
    if steps:
        pending["steps"] = steps
        attrs[PENDING_KEY] = pending
    else:
        attrs.pop(PENDING_KEY, None)
    message.content_attributes = attrs


async def finish_ingest(
    db: AsyncSession,
    message_id: int,
    *,
    record_usage: Callable[[], Awaitable[None]],
    dispatch_events: Callable[[IngestFacts], Awaitable[None]],
) -> None:
    """Record usage, then publish, for each of the two still owed.

    The usage step is crossed off before ``record_usage`` runs, so the usage
    row's own commit carries it (``CRUDMixin.save`` commits the whole session);
    when nothing is billed the explicit commit below does. Either way the step
    and its row land together or not at all. The events step is crossed off
    after publishing: listeners read the message by id, so they must run after
    its commit, and a crash in between publishes again rather than never.
    """
    message = await _lock(db, message_id)
    pending = _owed(message) if message is not None else None
    if pending is None:
        return

    if _STEP_USAGE in (pending.get("steps") or []):
        _cross_off(message, _STEP_USAGE)
        db.add(message)
        await record_usage()
        await db.commit()
        message = await _lock(db, message_id)
        pending = _owed(message) if message is not None else None
        if pending is None:
            return

    if _STEP_EVENTS in (pending.get("steps") or []):
        # The row stays locked by ``_lock`` until the commit below, while every
        # listener runs inline. They only read it, ``send_task`` or publish; one
        # that wrote this row through its own session would wait on this lock
        # while we await it: a deadlock the database cannot see.
        await dispatch_events(
            IngestFacts(
                conversation_created=bool(pending.get("conversation_created")),
                reopened_from=pending.get("reopened_from"),
            )
        )
        _cross_off(message, _STEP_EVENTS)
        db.add(message)
        await db.commit()


async def abandon_ingest(db: AsyncSession, message_id: int) -> bool:
    """Stop owing ``message_id``'s steps without performing them.

    For a message nothing can finish — its contact, conversation or inbox is
    gone, or its resume names no channel — so the recovery sweep stops picking
    it. False when it was no longer owing anything.
    """
    message = await _lock(db, message_id)
    if message is None or _owed(message) is None:
        await db.rollback()
        return False
    attrs = dict(message.content_attributes or {})
    attrs.pop(PENDING_KEY, None)
    message.content_attributes = attrs
    db.add(message)
    await db.commit()
    return True


async def dispatch_inbound_events(
    dispatcher: UcEventDispatcher,
    payload: dict,
    facts: IngestFacts,
    *,
    conversation_status: str,
    publish_message: bool = True,
) -> None:
    """Publish what every inbound message publishes.

    ``payload`` is the ``MESSAGE_CREATED`` body. ``publish_message`` is off
    only for mail filed straight into the archive, which nothing may react to:
    the inbox list alone learns the archive grew.
    """
    carrier_id = payload.get("carrier_id")
    inbox_id = payload.get("inbox_id")
    if publish_message:
        await dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {**payload, "event": UcEventType.MESSAGE_CREATED.value},
        )
        if facts.conversation_created:
            await dispatcher.dispatch(
                UcEventType.CONVERSATION_CREATED,
                {**payload, "event": UcEventType.CONVERSATION_CREATED.value},
            )
        if facts.reopened_from and facts.reopened_from != conversation_status:
            await dispatcher.dispatch(
                UcEventType.CONVERSATION_STATUS_CHANGED,
                {
                    "carrier_id": carrier_id,
                    "conversation_id": payload.get("conversation_id"),
                    "old_status": facts.reopened_from,
                    "new_status": conversation_status,
                    "event": UcEventType.CONVERSATION_STATUS_CHANGED.value,
                },
            )
    await dispatcher.dispatch(
        UcEventType.INBOX_UPDATED,
        {
            "carrier_id": carrier_id,
            "inbox_id": inbox_id,
            "event": UcEventType.INBOX_UPDATED.value,
        },
    )


async def find_ingested_message(
    db: AsyncSession, *, inbox_id: int, source_id: str
) -> UcMessage | None:
    """The inbound message this inbox already stored under ``source_id``.

    A provider's message id identifies one arrival, so seeing it again on the
    same inbox is a redelivery. Incoming only: an outbound record carries the
    id the provider gave our own send.
    """
    result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.inbox_id == inbox_id,
            UcMessage.source_id == source_id,
            UcMessage.message_type == MessageType.incoming,
        )
        .order_by(UcMessage.id)
        .limit(1)
    )
    return result.first()
