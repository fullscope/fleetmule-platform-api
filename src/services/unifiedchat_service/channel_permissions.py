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
"""

from fastapi import HTTPException, status
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import ChannelType, UcMessage
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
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


async def get_allowed_channels(
    session: AsyncSession, user: User, inbox: UcInbox
) -> set[str]:
    """Return the channel keys *user* may send on / view for *inbox*.

    Holders of ``inboxes.manage`` (carrier owner/admin) — and any caller on a
    platform inbox (``carrier_id IS NULL``) — get every channel. Otherwise a
    channel is allowed only when at least one of the user's carrier roles is
    toggled on for it.
    """
    if inbox.carrier_id is None:
        return set(ALL_CHANNELS)
    if await has_carrier_permission(
        session, user, inbox.carrier_id, _MANAGE_PERMISSION
    ):
        return set(ALL_CHANNELS)

    perms = _role_permissions_map(inbox)
    role_names = await get_user_carrier_role_names(session, user, inbox.carrier_id)
    allowed: set[str] = set()
    for channel in ALL_CHANNELS:
        channel_roles = perms.get(channel) or {}
        if any(channel_roles.get(name) for name in role_names):
            allowed.add(channel)
    return allowed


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

    Unknown / unresolved channel types are left to the caller's own validation
    (the send path rejects them with a 400 separately).
    """
    channel = _channel_for_message_type(channel_type)
    if channel is None:
        return
    allowed = await get_allowed_channels(session, user, inbox)
    if channel not in allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Your role doesn't have access to this channel",
        )
