"""Flatten the inbox composer's markup for the channels that carry plain text.

The composer is a ``contentEditable`` and posts its ``innerHTML`` whatever the
channel. Email sends that markup as the message body. SMS and Telegram have no
markup: sent as it comes, a pasted block reaches the contact's phone as
``<div>Name: TERRY WEBB</div>`` and every ``&`` as ``&amp;``.

So the endpoints flatten the body before it is signed, sent and stored. Lines
keep their breaks, a list item its marker, and a link its URL after the label,
since the label alone is no use in a text message; the rest of the formatting
(bold, italic, code) has no plain-text form and is dropped.

Text that carries none of the composer's markup is returned untouched: the same
endpoints take plain text from the agent, and an HTML parser reads a bare ``&``
or ``<`` in it as markup (``license&registration`` decodes to
``license®istration``).
"""

import re
from html.parser import HTMLParser

from fleetmule_core.models.uc_message import ChannelType

#: The channels whose transport is plain text.
PLAIN_TEXT_CHANNELS = (ChannelType.sms, ChannelType.telegram)

# The elements an editor writes. Which of them is the browser's choice (``<b>``
# or ``<strong>``, ``<div>`` or ``<p>``), so both spellings are here.
_BLOCK_TAGS = frozenset("blockquote div h1 h2 h3 h4 h5 h6 li ol p pre ul".split())
_TAGS = _BLOCK_TAGS | frozenset(
    "a b br code del em font i s span strike strong u".split()
)

# What a browser's ``innerHTML`` can hold that plain text does not: one of those
# elements, or one of the four characters it escapes in a text node. A message
# with neither is already the text that was typed.
_MARKUP_RE = re.compile(
    rf"</?(?:{'|'.join(sorted(_TAGS))})(?:\s[^<>]*)?/?>"
    r"|&(?:amp|lt|gt|nbsp);",
    re.IGNORECASE,
)

# The editor pads an empty ``<code>`` with a zero-width space to hold the caret.
_ZERO_WIDTH_SPACE = "\u200b"
_NBSP = "\xa0"


class _Flattener(HTMLParser):
    """Collect the text of composer markup, one line per block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text = ""
        # One entry per open list: the next number of an ``<ol>``, ``None``
        # for a ``<ul>``.
        self._lists: list[int | None] = []
        # A list item's marker, held until the item has text to put it before.
        self._marker = ""
        # The open link's ``href`` and where its label starts in ``text``.
        self._link: tuple[str, int] | None = None

    def _break(self) -> None:
        """End the current line, unless it is already ended or nothing is written."""
        if self.text and not self.text.endswith("\n"):
            self.text += "\n"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _TAGS:
            # Not an element, then: text that happens to hold a ``<``, which
            # the parser took for one. It stays in the message.
            self.handle_data(self.get_starttag_text() or "")
        elif tag == "br":
            self.text += "\n"
        elif tag == "a":
            self._link = (dict(attrs).get("href") or "", len(self.text))
        elif tag in _BLOCK_TAGS:
            self._break()
            if tag == "ul":
                self._lists.append(None)
            elif tag == "ol":
                self._lists.append(1)
            elif tag == "li":
                self._marker = self._next_marker()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # ``<br/>``: nothing was opened, so there is no end tag to handle.
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag not in _TAGS:
            self.handle_data(f"</{tag}>")
        elif tag == "a":
            self._close_link()
        elif tag in _BLOCK_TAGS:
            self._break()
            if tag in ("ul", "ol") and self._lists:
                self._lists.pop()
            elif tag == "li":
                self._marker = ""

    def handle_data(self, data: str) -> None:
        if self._marker and data.strip():
            self.text += self._marker
            self._marker = ""
        self.text += data

    def _next_marker(self) -> str:
        if not self._lists or self._lists[-1] is None:
            return "- "
        number = self._lists[-1]
        self._lists[-1] = number + 1
        return f"{number}. "

    def _close_link(self) -> None:
        if self._link is None:
            return
        href, start = self._link
        self._link = None
        label = self.text[start:].strip()
        if not href or href in label:
            return
        self.text += f" ({href})" if label else href


def to_plain_text(content: str | None) -> str:
    """Return ``content`` as the plain text an SMS or Telegram message carries.

    Composer markup is flattened; anything else comes back as it was given.
    """
    text = content or ""
    if not _MARKUP_RE.search(text):
        return text

    parser = _Flattener()
    parser.feed(text)
    parser.close()

    flattened = parser.text.replace(_NBSP, " ").replace(_ZERO_WIDTH_SPACE, "")
    return "\n".join(line.rstrip() for line in flattened.split("\n")).strip()
