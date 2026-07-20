"""Append a sender's name/role signature to outbound message text.

This lives at the ``unifiedchat_service`` package level rather than inside any
one channel module because all three send paths (sms, email, telegram) share
it. The platform persists the plain body; only the text transmitted to the
external channel carries the signature.

Both the name and the role are attacker-influenced free text, so each channel
formatter neutralises them for its own rendering context:
  - telegram is sent with ``parse_mode="Markdown"`` -> escape Markdown control
    characters so a name like ``A_B`` can't break entity parsing (Telegram 400).
  - email is HTML -> ``html.escape`` the name/role.
  - sms is plain text -> no escaping needed.
"""

import html

from fleetmule_core.models.uc_message import ChannelType

# Defence-in-depth cap on the signature fields. The schema already truncates
# (see ``MessageCreate``); this guards any other caller of these helpers.
MAX_SIGNATURE_FIELD_LEN = 100

# Telegram legacy "Markdown" parse mode entity markers. Prefixing each with a
# backslash makes Telegram treat it as a literal character.
_TELEGRAM_MARKDOWN_CHARS = ("\\", "_", "*", "`", "[")


def _clean(value: str | None) -> str:
    """Strip and length-cap a signature field."""
    return (value or "").strip()[:MAX_SIGNATURE_FIELD_LEN]


def _escape_telegram_markdown(text: str) -> str:
    """Escape legacy-Markdown control characters so ``text`` renders literally."""
    for char in _TELEGRAM_MARKDOWN_CHARS:
        text = text.replace(char, f"\\{char}")
    return text


def build_signed_content(
    content: str,
    channel_type: str,
    sender_name: str | None,
    sender_role: str | None,
) -> str:
    """Return ``content`` with the sender's name/role appended, formatted for
    the channel. Returns the body unchanged when there's no name or no text.

    Used by the plain-text/Markdown channels (telegram, sms). Email composes its
    signature separately via :func:`build_email_signature_html` because the
    outbound body there is rich HTML the endpoint can't see.

    Formatting mirrors how each channel reads best:
      - sms is plain text and signs off below with real newlines.
      - telegram prefixes a "Name (Role) wrote:" header above the message, with
        the name/role escaped for Markdown.
    """
    name = _clean(sender_name)
    body = content or ""
    if not name or not body.strip():
        return body

    role = _clean(sender_role)

    if channel_type == ChannelType.telegram:
        safe_name = _escape_telegram_markdown(name)
        safe_role = _escape_telegram_markdown(role)
        who = f"{safe_name} ({safe_role})" if role else safe_name
        return f"{who} wrote:\n\n{body}"

    # sms (and any other plain-text channel)
    signature = f"{name}\n{role}" if role else name
    return f"{body}\n\n{signature}"


def build_email_signature_html(
    sender_name: str | None,
    sender_role: str | None,
) -> str:
    """Return an HTML signature block to append to an email body, or ``""``.

    The name/role are ``html.escape``-d so formatting characters in them can't
    inject markup into the outgoing email. Returns ``""`` when there's no name,
    so callers can append unconditionally.
    """
    name = _clean(sender_name)
    if not name:
        return ""

    role = _clean(sender_role)
    signature = (
        f"{html.escape(name)}<br>{html.escape(role)}" if role else html.escape(name)
    )
    return f"<br><br>{signature}"
