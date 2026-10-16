"""Per-role channel access for unified-chat inboxes.

Carrier owner/admin — anyone holding ``inboxes.manage`` — always have full
send + view access to every channel. For every other carrier role (built-in
or custom) the owner/admin explicitly toggles access per channel; the toggles
live in ``UcInbox.additional_attributes["channel_role_permissions"]`` as a
``{channel: {role_name: bool}}`` map. A missing entry means disabled, so
channels are off by default for non-owner/admin roles.

The platform primary inbox (``carrier_id IS NULL``) is only reachable by
``super_admin``/``admin`` via ``UcScope.include_null`` and is left fully open
here — there is no carrier role layer to consult for it.

A conversation is judged at its own carrier (``UcConversation.carrier_id``,
the column the UC scope filters on) — see :class:`ChannelAccess`. Every read of
a conversation or its messages, and every send on one, goes through that one
rule; :func:`get_allowed_channels` is for actions on an inbox itself (starting
a conversation, a call, a voice token).
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import sqlalchemy as sa
from fastapi import HTTPException, status
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import (
    has_carrier_permission,
    holders_of,
)
from sqlalchemy.orm import aliased
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    CHANNEL_PHONE,
    CHANNEL_TELEGRAM,
)

_MANAGE_PERMISSION = "inboxes.manage"
_ATTR_KEY = "channel_role_permissions"

# Channel keys gated by this module — the same keys used by the inbox channel
# config and the settings modal.
ALL_CHANNELS: frozenset[str] = frozenset(
    {CHANNEL_EMAIL, CHANNEL_TELEGRAM, CHANNEL_PHONE}
)

# A message's ``channel_type`` maps onto exactly one channel key. SMS and voice
# calls both belong to the ``phone`` channel.
_CHANNEL_BY_MESSAGE_TYPE: dict[str, str] = {
    ChannelType.email: CHANNEL_EMAIL,
    ChannelType.telegram: CHANNEL_TELEGRAM,
    ChannelType.sms: CHANNEL_PHONE,
    ChannelType.phone_call: CHANNEL_PHONE,
}

# Inverse: the ``channel_type`` values that make up each channel. Used to push
# the view filter down into SQL.
_MESSAGE_TYPES_BY_CHANNEL: dict[str, tuple[str, ...]] = {
    CHANNEL_EMAIL: (ChannelType.email,),
    CHANNEL_TELEGRAM: (ChannelType.telegram,),
    CHANNEL_PHONE: (ChannelType.sms, ChannelType.phone_call),
}


def _channel_for_message_type(channel_type: str | None) -> str | None:
    """Map a message ``channel_type`` onto an inbox channel key (or ``None``)."""
    if channel_type is None:
        return None
    return _CHANNEL_BY_MESSAGE_TYPE.get(channel_type)


def _role_permissions_map(inbox: UcInbox) -> dict[str, dict[str, bool]]:
    """Read the ``{channel: {role_name: bool}}`` map off the inbox row."""
    attrs = inbox.additional_attributes or {}
    if not isinstance(attrs, dict):
        return {}
    raw = attrs.get(_ATTR_KEY) or {}
    return raw if isinstance(raw, dict) else {}


async def get_user_carrier_role_names(
    session: AsyncSession, user: User, carrier_id: int
) -> set[str]:
    """Return the names of every carrier role *user* holds at *carrier_id*."""
    result = await session.exec(
        select(CarrierRole.name)
        .join(UserCarrierRole, UserCarrierRole.carrier_role_id == CarrierRole.id)
        .where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier_id,
        )
    )
    return set(result.all())


def _toggled_channels(inbox: UcInbox, role_names: set[str]) -> set[str]:
    """Channels toggled on for any of ``role_names`` on ``inbox``."""
    perms = _role_permissions_map(inbox)
    allowed: set[str] = set()
    for channel in ALL_CHANNELS:
        channel_roles = perms.get(channel) or {}
        if any(channel_roles.get(name) for name in role_names):
            allowed.add(channel)
    return allowed


async def _carrier_grant(
    session: AsyncSession, user: User, carrier_id: int
) -> tuple[bool, set[str]]:
    """``(holds inboxes.manage, role names)`` for *user* at *carrier_id*."""
    manages = await has_carrier_permission(
        session, user, carrier_id, _MANAGE_PERMISSION
    )
    role_names = (
        set()
        if manages
        else await get_user_carrier_role_names(session, user, carrier_id)
    )
    return manages, role_names


async def get_allowed_channels(
    session: AsyncSession, user: User, inbox: UcInbox
) -> set[str]:
    """Return the channel keys *user* may send on / view for *inbox* itself.

    For an action on the inbox (starting a conversation, a call, a voice
    token); an existing conversation's are :func:`conversation_channels`.

    Holders of ``inboxes.manage`` (carrier owner/admin) — and any caller on a
    platform inbox (``carrier_id IS NULL``) — get every channel. Otherwise a
    channel is allowed only when at least one of the user's carrier roles is
    toggled on for it.
    """
    allowed = await allowed_channels_for_inboxes(session, user, [inbox])
    return allowed[inbox.id]


async def allowed_channels_for_inboxes(
    session: AsyncSession, user: User, inboxes: Iterable[UcInbox]
) -> dict[int, set[str]]:
    """:func:`get_allowed_channels` for many inboxes, by inbox id.

    The role lookups are made once per carrier rather than once per inbox.
    """
    by_carrier: dict[int, tuple[bool, set[str]]] = {}
    out: dict[int, set[str]] = {}
    for inbox in inboxes:
        carrier_id = inbox.carrier_id
        if carrier_id is None:
            out[inbox.id] = set(ALL_CHANNELS)
            continue
        if carrier_id not in by_carrier:
            by_carrier[carrier_id] = await _carrier_grant(session, user, carrier_id)
        manages, role_names = by_carrier[carrier_id]
        out[inbox.id] = (
            set(ALL_CHANNELS) if manages else _toggled_channels(inbox, role_names)
        )
    return out


async def users_with_channel(
    session: AsyncSession,
    user_ids: Iterable[int],
    inboxes: Iterable[UcInbox],
    channel: str,
) -> set[tuple[int, int]]:
    """``(user_id, inbox_id)`` for every carrier inbox where the user holds
    *channel* — :func:`get_allowed_channels` for many users at once, in two
    queries. Platform inboxes (no carrier) are left to the caller."""
    users = set(user_ids)
    carrier_inboxes = [inbox for inbox in inboxes if inbox.carrier_id is not None]
    carrier_ids = {inbox.carrier_id for inbox in carrier_inboxes}
    if not users or not carrier_ids:
        return set()
    managers = {
        (user_id, carrier_id)
        for user_id, carrier_id in await holders_of(session, _MANAGE_PERMISSION)
        if user_id in users and carrier_id in carrier_ids
    }
    result = await session.exec(
        select(UserCarrierRole.user_id, UserCarrierRole.carrier_id, CarrierRole.name)
        .join(CarrierRole, UserCarrierRole.carrier_role_id == CarrierRole.id)
        .where(
            UserCarrierRole.user_id.in_(users),
            UserCarrierRole.carrier_id.in_(carrier_ids),
        )
    )
    role_names: dict[tuple[int, int], set[str]] = {}
    for user_id, carrier_id, name in result.all():
        role_names.setdefault((user_id, carrier_id), set()).add(name)
    held: set[tuple[int, int]] = set()
    for inbox in carrier_inboxes:
        for user_id in users:
            key = (user_id, inbox.carrier_id)
            if key in managers or channel in _toggled_channels(
                inbox, role_names.get(key, set())
            ):
                held.add((user_id, inbox.id))
    return held


# Every ``channel_type`` that belongs to some channel.
_CHANNELLED_MESSAGE_TYPES: tuple[str, ...] = tuple(_CHANNEL_BY_MESSAGE_TYPE)


_PLATFORM_ROLES = (SystemRoleEnum.super_admin, SystemRoleEnum.admin)


@dataclass(frozen=True)
class _CarrierChannels:
    """One carrier's channels for a user: per inbox it owns, and off them."""

    by_inbox: dict[int, frozenset[str]]
    elsewhere: frozenset[str]


@dataclass(frozen=True)
class ChannelAccess:
    """The channels a user holds on conversations, by carrier and inbox.

    A conversation is judged at its own carrier, ``UcConversation.carrier_id``
    — the column the UC scope filters on. On an inbox that carrier owns, that
    inbox's toggles apply. On any other inbox, the carrier's toggles on all of
    its inboxes combined apply: no toggle the carrier set is on that inbox.
    The case is a carrier's conversation left on the platform primary inbox,
    which contact merge does when it hands a guest's thread to a carrier
    contact. A platform conversation (no carrier) is open to super_admin and
    admin, as the UC scope has it, and to no one else; a carrier the user
    holds no role in gives nothing.
    """

    platform: bool
    carriers: dict[int, _CarrierChannels] = field(default_factory=dict)

    def channels(self, carrier_id: int | None, inbox_id: int | None) -> set[str]:
        """Channels held on a conversation of *carrier_id* on *inbox_id*."""
        if carrier_id is None:
            return set(ALL_CHANNELS) if self.platform else set()
        held = self.carriers.get(carrier_id)
        if held is None:
            return set()
        return set(held.by_inbox.get(inbox_id, held.elsewhere))

    def _pieces(self) -> list[tuple[frozenset[str], object]]:
        """``(channels, SQL condition on UcConversation)`` covering every
        conversation that holds any channel; anything else holds none."""
        pieces: list[tuple[frozenset[str], object]] = []
        uniform: dict[frozenset[str], list[int]] = {}
        if self.platform:
            pieces.append((ALL_CHANNELS, UcConversation.carrier_id.is_(None)))
        for carrier_id, held in self.carriers.items():
            values = {*held.by_inbox.values(), held.elsewhere}
            if len(values) == 1:
                uniform.setdefault(held.elsewhere, []).append(carrier_id)
                continue
            groups: dict[frozenset[str], list[int]] = {}
            for inbox_id, allowed in held.by_inbox.items():
                groups.setdefault(allowed, []).append(inbox_id)
            at_carrier = UcConversation.carrier_id == carrier_id
            for allowed, inbox_ids in groups.items():
                pieces.append(
                    (
                        allowed,
                        sa.and_(at_carrier, UcConversation.inbox_id.in_(inbox_ids)),
                    )
                )
            pieces.append(
                (
                    held.elsewhere,
                    sa.and_(
                        at_carrier, UcConversation.inbox_id.not_in(list(held.by_inbox))
                    ),
                )
            )
        for allowed, carrier_ids in uniform.items():
            pieces.append((allowed, UcConversation.carrier_id.in_(sorted(carrier_ids))))
        return [(allowed, cond) for allowed, cond in pieces if allowed]


async def channel_access(
    session: AsyncSession, user: User, carrier_ids: Iterable[int | None]
) -> ChannelAccess:
    """:class:`ChannelAccess` for *user* over the conversations of
    *carrier_ids* (and platform ones, for super_admin/admin)."""
    ids = sorted({cid for cid in carrier_ids if cid is not None})
    inboxes_by_carrier: dict[int, list[UcInbox]] = {cid: [] for cid in ids}
    if ids:
        result = await session.exec(select(UcInbox).where(UcInbox.carrier_id.in_(ids)))
        for inbox in result.all():
            inboxes_by_carrier[inbox.carrier_id].append(inbox)
    carriers: dict[int, _CarrierChannels] = {}
    for carrier_id, inboxes in inboxes_by_carrier.items():
        manages, role_names = await _carrier_grant(session, user, carrier_id)
        if manages:
            by_inbox = {inbox.id: ALL_CHANNELS for inbox in inboxes}
            elsewhere = ALL_CHANNELS
        else:
            by_inbox = {
                inbox.id: frozenset(_toggled_channels(inbox, role_names))
                for inbox in inboxes
            }
            elsewhere = frozenset().union(*by_inbox.values())
        carriers[carrier_id] = _CarrierChannels(by_inbox=by_inbox, elsewhere=elsewhere)
    return ChannelAccess(platform=user.role in _PLATFORM_ROLES, carriers=carriers)


async def conversation_channels(
    session: AsyncSession, user: User, conversation: UcConversation
) -> set[str]:
    """The channels *user* holds on *conversation* (:class:`ChannelAccess`)."""
    access = await channel_access(session, user, [conversation.carrier_id])
    return access.channels(conversation.carrier_id, conversation.inbox_id)


def visible_conversations_clause(access: ChannelAccess):
    """SQL condition on ``UcConversation``: :func:`conversation_visible`.

    A conversation outside ``access`` is not visible. Used by the conversation
    list and its counts alike, so filtering happens before ``LIMIT`` and the
    two always agree.
    """
    msg = aliased(UcMessage)
    branches = []
    for allowed, in_group in access._pieces():
        if is_unrestricted(set(allowed)):
            branches.append(in_group)
            continue
        on_allowed_channel = (
            sa.exists()
            .where(
                msg.conversation_id == UcConversation.id,
                msg.channel_type.in_(sorted(allowed_channel_types(set(allowed)))),
            )
            .correlate(UcConversation)
        )
        on_any_channel = (
            sa.exists()
            .where(
                msg.conversation_id == UcConversation.id,
                msg.channel_type.in_(_CHANNELLED_MESSAGE_TYPES),
            )
            .correlate(UcConversation)
        )
        branches.append(sa.and_(in_group, sa.or_(on_allowed_channel, ~on_any_channel)))
    return sa.or_(*branches) if branches else sa.false()


def viewable_messages_clause(access: ChannelAccess):
    """SQL condition on ``UcMessage`` joined to its ``UcConversation``: the
    caller may view the message.

    The conversation's channels apply, as the message list keys them.
    Activity entries (no channel) are viewable in any conversation the caller
    holds a channel on.
    """
    branches = []
    for allowed, in_group in access._pieces():
        if is_unrestricted(set(allowed)):
            branches.append(in_group)
            continue
        branches.append(
            sa.and_(
                in_group,
                sa.or_(
                    UcMessage.channel_type.is_(None),
                    UcMessage.channel_type.in_(
                        sorted(allowed_channel_types(set(allowed)))
                    ),
                ),
            )
        )
    return sa.or_(*branches) if branches else sa.false()


def is_unrestricted(allowed: set[str]) -> bool:
    """True when *allowed* covers every channel (no view filtering needed)."""
    return ALL_CHANNELS.issubset(allowed)


def message_channel_allowed(allowed: set[str], channel_type: str | None) -> bool:
    """Whether a message with ``channel_type`` is viewable given *allowed*.

    Messages with no channel (activity / system entries such as status changes
    and assignments) are always visible.
    """
    channel = _channel_for_message_type(channel_type)
    if channel is None:
        return True
    return channel in allowed


def allowed_channel_types(allowed: set[str]) -> set[str]:
    """Translate allowed channel keys into the ``channel_type`` values they
    cover, for use in a SQL ``IN`` filter."""
    types: set[str] = set()
    for channel in allowed:
        types.update(_MESSAGE_TYPES_BY_CHANNEL.get(channel, ()))
    return types


async def get_conversation_channels(
    session: AsyncSession, conversation_ids: list[int]
) -> dict[int, set[str]]:
    """Return ``{conversation_id: {channel_key, ...}}`` for the given ids.

    Only channels that actually appear on a message are included; a
    conversation with nothing but activity entries (or no messages) maps to an
    empty set.
    """
    if not conversation_ids:
        return {}
    result = await session.exec(
        select(UcMessage.conversation_id, UcMessage.channel_type)
        .where(
            UcMessage.conversation_id.in_(conversation_ids),
            UcMessage.channel_type.isnot(None),
        )
        .distinct()
    )
    out: dict[int, set[str]] = {}
    for conversation_id, channel_type in result.all():
        channel = _channel_for_message_type(channel_type)
        if channel is not None:
            out.setdefault(conversation_id, set()).add(channel)
    return out


def conversation_visible(allowed: set[str], present_channels: set[str]) -> bool:
    """Whether a conversation is visible given the user's *allowed* channels.

    A conversation is shown when the user can view *any* channel that appears
    in it (the "visible if any viewable channel" rule). Conversations with no
    channelled messages yet are shown as long as the user has access to at
    least one channel on the inbox.
    """
    if is_unrestricted(allowed):
        return True
    if not allowed:
        return False
    if not present_channels:
        return True
    return bool(present_channels & allowed)


async def assert_can_send_channel(
    session: AsyncSession,
    user: User,
    inbox: UcInbox,
    channel_type: str | None,
) -> None:
    """Raise 403 when *user* may not send on *channel_type* for *inbox*.

    For a send that starts something on the inbox itself; a send on an
    existing conversation is :func:`assert_can_send_on_conversation`.
    Unknown / unresolved channel types are left to the caller's own validation
    (the send path rejects them with a 400 separately).
    """
    channel = _channel_for_message_type(channel_type)
    if channel is None:
        return
    _refuse_channel(channel, await get_allowed_channels(session, user, inbox))


async def assert_can_send_on_conversation(
    session: AsyncSession,
    user: User,
    conversation: UcConversation,
    channel_type: str | None,
) -> None:
    """:func:`assert_can_send_channel` for a send on *conversation*, judged
    by the channels held on it (:class:`ChannelAccess`)."""
    channel = _channel_for_message_type(channel_type)
    if channel is None:
        return
    _refuse_channel(channel, await conversation_channels(session, user, conversation))


def _refuse_channel(channel: str, allowed: set[str]) -> None:
    if channel not in allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your role doesn't have access to this channel",
        )


async def conversation_visible_to(
    session: AsyncSession, user: User, conversation: UcConversation
) -> bool:
    """:func:`conversation_visible` for one conversation, read from the DB."""
    allowed = await conversation_channels(session, user, conversation)
    if is_unrestricted(allowed):
        return True
    present = await get_conversation_channels(session, [conversation.id])
    return conversation_visible(allowed, present.get(conversation.id, set()))


async def message_viewable_by(
    session: AsyncSession, user: User, msg: UcMessage
) -> bool:
    """Whether ``user`` may open ``msg`` — its attachments, its recording.

    Judged on the message's conversation (:class:`ChannelAccess`), as the
    message list is: the message's channel must be one the user holds there.
    Someone holding no channel there — a non-member included — opens
    nothing, activity entries included.
    """
    conversation = await UcConversation.find(session, msg.conversation_id)
    if conversation is None:
        return False
    allowed = await conversation_channels(session, user, conversation)
    return bool(allowed) and message_channel_allowed(allowed, msg.channel_type)


async def assert_can_act_on_conversation(
    session: AsyncSession, user: User, conversation: UcConversation
) -> None:
    """Raise 403 unless *user* may send on a channel of *conversation*.

    Changing a conversation (status, assignee, priority) or restoring it is
    working it, which takes a channel present in it — or, for one with no
    channelled messages yet, any channel held on it. A role toggled off
    every channel there (a viewer, a billing manager) only reads.
    """
    allowed = await conversation_channels(session, user, conversation)
    if is_unrestricted(allowed):
        return
    present = await get_conversation_channels(session, [conversation.id])
    if not conversation_visible(allowed, present.get(conversation.id, set())):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your role doesn't have access to this conversation's channels",
        )


async def assert_can_act_on_contacts(
    session: AsyncSession, user: User, carrier_id: int | None
) -> None:
    """Raise 403 unless *user* may send on some channel of *carrier_id*'s inboxes.

    Editing or blocking a contact changes who reaches the carrier's inboxes,
    so it takes the access to work them: a channel on any of them, or
    ``inboxes.manage``. Platform contacts (no carrier) are reachable only by
    platform staff through the UC scope and are left to it.
    """
    if carrier_id is None:
        return
    if await has_carrier_permission(session, user, carrier_id, _MANAGE_PERMISSION):
        return
    result = await session.exec(select(UcInbox).where(UcInbox.carrier_id == carrier_id))
    allowed = await allowed_channels_for_inboxes(session, user, result.all())
    if not any(allowed.values()):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your role doesn't have access to this carrier's inboxes",
        )
