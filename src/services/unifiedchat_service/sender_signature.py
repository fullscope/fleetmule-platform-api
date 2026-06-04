"""Append a sender's name/role signature to outbound message text.

This lives at the ``unifiedchat_service`` package level rather than inside any
one channel module because all three send paths (sms, email, telegram) share
it. The platform persists the plain body; only the text transmitted to the
external channel carries the signature.
"""

import html

from fleetmule_core.models.uc_message import ChannelType


def build_signed_content(
    content: str,
    channel_type: str,
    sender_name: str | None,
    sender_role: str | None,
) -> str:
    """Return ``content`` with the sender's name/role appended, formatted for
    the channel. Returns the body unchanged when there's no name or no text.

    Formatting mirrors how each channel reads best:
      - email is HTML, so the name/role sign off below with ``<br>`` (escaped).
      - sms is plain text and signs off below with real newlines.
      - telegram prefixes a "Name (Role) wrote:" header above the message.
    """
    name = (sender_name or "").strip()
    body = content or ""
    if not name or not body.strip():
        return body

    role = (sender_role or "").strip()

    if channel_type == ChannelType.email:
        signature = (
            f"{html.escape(name)}<br>{html.escape(role)}" if role else html.escape(name)
        )
        return f"{body}<br><br>{signature}"

    if channel_type == ChannelType.telegram:
        who = f"{name} ({role})" if role else name
        return f"{who} wrote:\n\n{body}"

    # sms (and any other plain-text channel)
    signature = f"{name}\n{role}" if role else name
    return f"{body}\n\n{signature}"
