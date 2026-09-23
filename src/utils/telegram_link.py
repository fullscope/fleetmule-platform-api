"""How this repo reads a user's Telegram link.

``users.telegram_chat_id`` is not the answer to "can we reach this person on
Telegram". Telegram answers a send to a deleted account, a blocked bot or a
chat that no longer exists with a permanent error, and fleetmule-core records
that on ``users.telegram_disconnected_at``; the chat id stays, so every
``u.telegram_chat_id is not None`` in this repo reported a dead link as
"Linked" — the state a carrier admin could not tell from a working one.

Two jobs, both here so each is written once rather than at every call site:

* Read the link — ``telegram_delivery_target`` (may we send?),
  ``telegram_link_is_dead`` (did it break, or was it never made?) and
  ``telegram_link_fields`` (how a read reports both). Eight sites kept their
  own copy of the expression before ENG-850.
* Read a failed send — ``dead_link_reason``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fleetmule_core.constants.telegram import TelegramDisconnectReason
from fleetmule_core.services import user_service

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fleetmule_core.services.telegram_share_service import TelegramSendOutcome


def telegram_delivery_target(user) -> str | None:
    """The chat id we may send *user* a Telegram message at, or ``None``."""
    return user_service.telegram_delivery_target(user)


def dead_link_reason(outcome: TelegramSendOutcome) -> TelegramDisconnectReason | None:
    """Why *outcome* means this chat id is gone, or ``None`` if it does not.

    The one question a caller holding a user's link has to ask of a failed
    send. ``None`` deliberately covers two unlike cases — the failure was
    transient, or it was about the message — because the caller's move is the
    same for both: do not unlink anybody.

    A ``chat_unreachable`` outcome always carries its reason, so the fallback
    is unreachable in practice. It is here so no caller has to write ``None``
    into the column the web app maps, and ``chat_not_found`` is the member
    that claims least about why.
    """
    if not outcome.chat_unreachable:
        return None
    return outcome.reason or TelegramDisconnectReason.chat_not_found


def telegram_link_is_dead(user) -> bool:
    """Whether *user* had a Telegram link and Telegram has since refused it.

    Tells "never connected" from "connected, then died" — two states that read
    the same off ``telegram_chat_id`` and need different things from the
    person.
    """
    return user.telegram_disconnected_at is not None


def telegram_link_fields(user) -> dict:
    """The three fields a user's Telegram link is reported with.

    Splat into the member/admin read schemas::

        CarrierMemberRead(..., **telegram_link_fields(u))

    ``has_telegram`` means *reachable*, so a picker or a "can this person be
    DM'd" gate keyed on it refuses a dead link the same way it refuses one that
    was never made. ``telegram_disconnected`` is what tells the two apart, and
    is the field a screen needs to say "their Telegram is disconnected" rather
    than "not linked" — the reader's next step is different for each.
    """
    return {
        "has_telegram": telegram_delivery_target(user) is not None,
        "telegram_disconnected": telegram_link_is_dead(user),
        "telegram_disconnected_reason": user.telegram_disconnected_reason,
    }
