"""Which Telegram chats a carrier may point an automation at.

A notification rule's or scheduled task's ``telegram_chat_ids`` are free-form
strings on the wire, and the bot is a member of every customer's groups — so
an unchecked id can name another carrier's room. The ``safety_event_created`` path makes that concrete: it
delivers the event text *and* the dashcam footage
(``workers/tasks/safety_event_video_dispatch.py``).

A chat counts as a destination only when it is an active connection row for
that same carrier — a ``bot_allowed_groups`` row (a group Molly was connected
to) or a ``bot_allowed_dms`` row (a whitelisted DM user). Writing either takes
``clients.edit``, so a destination stops being "whatever a caller typed" and
becomes "a chat somebody deliberately connected, with their user id recorded
against it".

Note what that does *not* establish: it does not prove the carrier is entitled
to the chat. ``POST /carriers/{client_id}/bot-groups/`` takes a group id on
trust — no check that the bot is in the group, and no guard against a group
another carrier has already connected, both of which the in-chat connect flow
does apply. So a ``clients.edit`` holder can still mint the connection this
module trusts. What this module buys is that the automations path has one
auditable source of destinations instead of none.

Deliberately *not* a source: ``users.telegram_chat_id``. A carrier member's
own linked chat looks like a safe destination, but that column is
self-asserted — ``PATCH /api/v1/users/me`` writes it straight from the
request body — so honouring it would let a single user re-open the hole this
module closes, by pointing their own profile at another carrier's group and
then naming it in a rule. The supported way to notify a person is to add
them to the DM whitelist (``POST /carriers/{client_id}/bot-dms/from-member``),
which is the carrier's decision rather than that person's own.

Checked at every point a destination is read, on purpose:

- create/update (``api/v1/endpoints/notification_automations.py`` and
  ``scheduled_tasks.py``) refuse an unconnected id, so the caller gets an
  error naming it;
- the text and video delivery paths, the video rate-limit retry, and both
  scheduled-task runners each drop one before sending. That is what covers
  rows written before this check existed, and a group disconnected from the
  carrier afterwards — neither of which create-time validation can see.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import HTTPException, status
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from sqlalchemy.orm.attributes import set_committed_value
from sqlmodel import select

logger = structlog.get_logger(__name__)


def _normalize(chat_id: object) -> str:
    """Canonicalize a chat id for comparison.

    Both sides run through this — stored connections and caller-supplied ids
    alike — so surrounding whitespace on either side never becomes a false
    rejection.

    Takes ``object`` because a rule's destinations live in a JSON column and
    hold whatever the row holds. The API only ever writes strings, but a row
    edited by hand can carry the id as a number, and ``-100123`` names the
    same chat as ``"-100123"``. Coercing beats raising ``AttributeError``
    inside a Celery task over a data oddity.
    """
    return str(chat_id).strip()


def normalize_chat_ids(chat_ids: list[Any]) -> set[str]:
    """Canonicalize *chat_ids* into a set for comparison, dropping blanks.

    The set counterpart to :func:`split_connected`'s left-hand side, for a
    caller holding a list it wants to compare *against* rather than filter —
    the update endpoint asking which supplied ids are not already on the rule.
    Public for the same reason ``split_connected`` is: a stored list can carry
    a padded string or a bare number (see :func:`_normalize`), and a caller
    that compares raw values would read ``-100123`` and ``"-100123"`` as two
    different destinations.
    """
    return {normalized for raw in chat_ids if (normalized := _normalize(raw))}


async def get_connected_chat_ids(db, carrier_id: int) -> set[str]:
    """Return every Telegram chat id *carrier_id* has connected.

    Blank values are dropped — an empty string is not a destination. Both
    tables spell the tenant column ``client_id``; it holds the same carrier
    id this argument does.
    """
    group_ids = (
        await db.exec(
            select(BotAllowedGroup.telegram_group_id).where(
                BotAllowedGroup.client_id == carrier_id,
                BotAllowedGroup.is_active.is_(True),
            )
        )
    ).all()
    dm_ids = (
        await db.exec(
            select(BotAllowedDM.telegram_user_id).where(
                BotAllowedDM.client_id == carrier_id,
                BotAllowedDM.is_active.is_(True),
            )
        )
    ).all()

    return normalize_chat_ids([*group_ids, *dm_ids])


def split_connected(
    chat_ids: list[Any], connected_ids: set[str]
) -> tuple[list[Any], list[Any]]:
    """Split *chat_ids* against an already-resolved set of connected chats.

    Returns ``(connected, unconnected)``, preserving input order. Entries come
    back exactly as the caller supplied them: normalization is a comparison
    detail, and the caller's own strings are what it has to echo back in an
    error or hand to the sender.

    A blank entry appears in neither list. It is not a chat id at all — there
    is nothing to connect and nothing was ever delivered to it — so reporting
    it as a lost destination would be a standing false alarm. The API strips
    blanks on write; a row written before that could still carry one.

    Public so a caller checking many rules for one carrier (the audit script)
    can resolve the set once without re-implementing the comparison — a second
    copy of that rule is how an audit drifts from what delivery actually does.

    The set is whatever the caller resolved, which is not always the connected
    chats: the update endpoint passes the ids already stored on the rule, to
    separate the ones an edit would newly add from the ones it is only
    resending. Same comparison, different question — and comparing raw values
    there would answer it wrongly for a padded or numeric stored id.
    """
    connected: list[Any] = []
    unconnected: list[Any] = []
    for chat_id in chat_ids:
        normalized = _normalize(chat_id)
        if not normalized:
            continue
        target = connected if normalized in connected_ids else unconnected
        target.append(chat_id)
    return connected, unconnected


async def partition_chat_ids(
    db, carrier_id: int, chat_ids: list[Any]
) -> tuple[list[Any], list[Any]]:
    """Split *chat_ids* into ``(connected, unconnected)`` for one carrier."""
    if not chat_ids:
        return [], []

    return split_connected(chat_ids, await get_connected_chat_ids(db, carrier_id))


async def refuse_unconnected_chat_ids(
    db, carrier_id: int, chat_ids: list[Any], *, log_event: str
) -> None:
    """422 on any chat id *carrier_id* has not connected.

    The write-time half of this module: it gives the caller an error naming
    the id, which matters most on the agent surface, where the destination is
    chosen by a model from conversational input. *log_event* names the
    surface that refused, so each keeps its own line in the logs.
    """
    if not chat_ids:
        return

    _connected, unconnected = await partition_chat_ids(db, carrier_id, chat_ids)
    if not unconnected:
        return

    logger.warning(log_event, carrier_id=carrier_id, unconnected_chat_ids=unconnected)
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            "Telegram chat IDs not connected to this carrier: "
            f"{', '.join(str(c) for c in unconnected)}. Connect the chat to "
            "this carrier before using it in an automation."
        ),
    )


async def drop_unconnected_chat_ids(
    db,
    carrier_id: int,
    chat_ids: list[Any],
    *,
    connected_ids: set[str] | None = None,
    log_event: str = "notification_automation_telegram_destination_dropped",
    **log_fields,
) -> list[Any]:
    """Delivery-time filter: return only the chat ids *carrier_id* connected.

    Fails closed. Without a session the set cannot be read, so every id is
    dropped rather than sent unverified — the premise of this path is that a
    stored id may name a chat outside the carrier.

    *connected_ids* lets a caller filtering several rules for one carrier
    resolve the set once and still get the drop logging, rather than two
    SELECTs per rule against the same two tables. It must be the set for
    *carrier_id*: passing another carrier's would silently authorise that
    carrier's chats, which is the hole this module exists to close. ``None``
    means "read it here"; an empty set is a carrier with no connections and
    is honoured as such.

    A drop is logged as one line per delivery naming every id dropped, not one
    line per id: a stale rule fires once per event, and a carrier mid-burst
    would otherwise bury the log someone opened to read those drops. Extra
    *log_fields* (``rule_id``, ``event_type``, ...) are passed through so the
    line says which rule to go fix.
    """
    if not chat_ids:
        return []

    if connected_ids is None:
        if db is None:
            logger.error(
                "notification_automation_telegram_destination_unverifiable",
                carrier_id=carrier_id,
                dropped_chat_ids=list(chat_ids),
                reason="no db session",
                **log_fields,
            )
            return []
        connected_ids = await get_connected_chat_ids(db, carrier_id)

    connected, unconnected = split_connected(chat_ids, connected_ids)

    if unconnected:
        logger.error(
            log_event,
            carrier_id=carrier_id,
            dropped_chat_ids=unconnected,
            kept_count=len(connected),
            **log_fields,
        )

    return connected


async def restrict_task_to_connected_chats(db, task) -> None:
    """Drop a scheduled task's Telegram chats its carrier has not connected.

    The delivery-time half for scheduled tasks. ``deliver_output`` in
    fleetmule-core reads ``task.telegram_chat_ids`` as stored, so the filtered
    list is put in its place for this delivery only: ``set_committed_value``
    changes the loaded value without marking the row dirty, so the runner's
    commit does not write it back and a chat reconnected later is a
    destination again.
    """
    stored = list(task.telegram_chat_ids or [])
    if not stored:
        return
    kept = await drop_unconnected_chat_ids(
        db,
        task.client_id,
        stored,
        log_event="scheduled_task_telegram_destination_dropped",
        task_id=task.id,
    )
    set_committed_value(task, "telegram_chat_ids", kept or None)
