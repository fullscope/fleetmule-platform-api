"""Flatten a Telegram rich message into the plain text the inbox stores.

Bot API 10.1 rich messages (``sendRichMessage``) arrive with no ``text`` or
``caption`` at all: the whole content is a tree in ``message.rich_message``,
``{"blocks": [...]}``. Molly sends every formatted answer this way — the
tgbot's ``send_rich_message_safe`` and core's ``telegram_share_service`` both
try it first — so reading only ``text`` stored each of them as an empty
message, and the inbox showed Molly's side of every group thread as blank
bubbles while Telegram showed the answers.

The result is plain text, the same form a ``text`` message is stored in (its
entities are dropped there too): paragraphs separated by a blank line, list
items one per line under their label, table rows as ``a | b``. A link keeps its
URL after the label, since the label alone ("Settings — Integrations") tells an
operator reading the inbox nothing about where it goes.

Shapes follow https://core.telegram.org/bots/api#richmessage. A rich text is a
string, an array of rich texts, or an object whose ``text`` is another rich
text; anything unrecognised is read for its ``text`` or ``blocks`` rather than
dropped, so a block type Telegram adds later still yields its words.
"""

from typing import Any

_MEDIA_LABELS = {
    "photo": "[Photo]",
    "video": "[Video]",
    "animation": "[GIF]",
    "audio": "[Audio]",
    "voice_note": "[Voice message]",
    "map": "[Map]",
}


def rich_message_to_text(rich_message: Any) -> str | None:
    """Plain text of a Telegram ``rich_message``, or ``None`` when it has none."""
    if not isinstance(rich_message, dict):
        return None
    text = _blocks(rich_message.get("blocks")).strip()
    return text or None


def _blocks(blocks: Any, sep: str = "\n\n") -> str:
    if not isinstance(blocks, list):
        return ""
    return sep.join(part for block in blocks if (part := _block(block)))


def _block(block: Any) -> str:
    if not isinstance(block, dict):
        return ""
    kind = block.get("type")

    if kind == "divider":
        return "---"
    if kind in ("anchor", "thinking"):
        return ""
    if kind == "mathematical_expression":
        return str(block.get("expression") or "")
    if kind == "list":
        return _list(block.get("items"))
    if kind == "table":
        return _table(block)
    if kind == "details":
        return _join(_text(block.get("summary")), _blocks(block.get("blocks")))
    if kind == "blockquote":
        quoted = _blocks(block.get("blocks"))
        body = "\n".join(f"> {line}" if line else ">" for line in quoted.split("\n"))
        return _join(body if quoted else "", _credit(block.get("credit")))
    if kind == "pullquote":
        return _join(_text(block.get("text")), _credit(block.get("credit")))
    if kind in ("collage", "slideshow"):
        return _join(_blocks(block.get("blocks")), _caption(block.get("caption")))
    if kind in _MEDIA_LABELS:
        return _caption(block.get("caption")) or _MEDIA_LABELS[kind]

    # paragraph, heading, pre, footer — and any block type added after this.
    if "text" in block:
        return _text(block.get("text"))
    return _blocks(block.get("blocks"))


def _list(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    lines: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "•")
        if item.get("has_checkbox"):
            label = f"{label} [{'x' if item.get('is_checked') else ' '}]"
        # Nested blocks (a paragraph, a sub-list) go under the label, indented
        # so a sub-list reads as one.
        body = _blocks(item.get("blocks"), sep="\n")
        first, *rest = body.split("\n") if body else [""]
        lines.append(f"{label} {first}".rstrip())
        lines.extend(f"  {line}" for line in rest)
    return "\n".join(lines)


def _table(block: dict) -> str:
    cells = block.get("cells")
    rows: list[str] = []
    for row in cells if isinstance(cells, list) else []:
        if not isinstance(row, list):
            continue
        texts = [_text(cell.get("text")) for cell in row if isinstance(cell, dict)]
        if any(texts):
            rows.append(" | ".join(texts))
    return _join(_text(block.get("caption")), "\n".join(rows), sep="\n")


def _caption(caption: Any) -> str:
    if not isinstance(caption, dict):
        return ""
    return _join(_text(caption.get("text")), _credit(caption.get("credit")), sep="\n")


def _credit(credit: Any) -> str:
    text = _text(credit)
    return f"— {text}" if text else ""


def _join(*parts: str, sep: str = "\n\n") -> str:
    return sep.join(part for part in parts if part)


def _text(rich: Any) -> str:
    if rich is None:
        return ""
    if isinstance(rich, str):
        return rich
    if isinstance(rich, list):
        return "".join(_text(part) for part in rich)
    if not isinstance(rich, dict):
        return ""

    kind = rich.get("type")
    if kind == "custom_emoji":
        return str(rich.get("alternative_text") or "")
    if kind == "mathematical_expression":
        return str(rich.get("expression") or "")
    if kind == "anchor":
        return ""

    label = _text(rich.get("text"))
    if kind == "url":
        url = str(rich.get("url") or "")
        # Only a web address is worth showing; a ``tg://user?id=`` mention link
        # would print an id where the reader expects a name.
        if url.startswith(("http://", "https://")) and url != label:
            return f"{label} ({url})" if label else url
    return label
