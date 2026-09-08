"""Strip the quoted reply chain off an email body.

Every reply on an email thread carries the whole thread inside it: the new
sentence at the top, then the message it answers, then the one before that.
Nothing upstream removes that, so a body persisted from IMAP/Gmail/Graph is
"what this person just said" plus N copies of what everyone already said.

That is poison for anything that reads a message to decide what it *is*. The
classifier already gets the earlier messages separately as thread context, and
the conversation analyser already gets them as transcript lines — so the quoted
copy is not new information, it is the same information a second time, weighted
by whichever matter happens to be longest. A fresh accident report at the top of
a reply gets read as a status update on the claim quoted underneath it.

This module is deliberately conservative. It cuts at the first marker that
begins a quote and keeps everything above it; if that would leave nothing (a
bottom-posted reply, a bare forward), it hands back the original text — losing
the message entirely is far worse than reading it twice.

The stored ``UcMessage.content`` is never modified: the UI still shows the email
as it arrived. This is a read-time filter for model input only.
"""

from __future__ import annotations

import re

# "On Fri, Aug 14, 2026 at 12:36 AM Someone <a@b.com> wrote:" — Gmail, Apple
# Mail, most mobile clients. The attribution can wrap, so the trailing "wrote:"
# is matched on its own line too (see ``_WROTE_TAIL``).
_ON_WROTE = re.compile(r"^\s*On\b.{0,400}\bwrote:\s*$", re.IGNORECASE | re.DOTALL)
_ON_START = re.compile(r"^\s*On\b.{0,200}$", re.IGNORECASE)
_WROTE_TAIL = re.compile(r"^.{0,200}\bwrote:\s*$", re.IGNORECASE)

# "-----Original Message-----" / "-----Forwarded message-----"
_ORIGINAL_MESSAGE = re.compile(
    r"^\s*-{2,}\s*(original|forwarded)\s+message\s*-{2,}\s*$", re.IGNORECASE
)

# Outlook's horizontal rule above the quoted block.
_OUTLOOK_DIVIDER = re.compile(r"^\s*[_-]{10,}\s*$")

# An Outlook/Exchange header block: "From:" followed closely by Sent/Date/To.
_FROM_HEADER = re.compile(r"^\s*(from|de|von)\s*:\s*\S", re.IGNORECASE)
_FOLLOWING_HEADER = re.compile(r"^\s*(sent|date|to|subject|cc)\s*:\s*\S", re.IGNORECASE)

# How far after a "From:" line to look for a corroborating header before
# treating it as a quote boundary rather than someone typing "From: the yard".
_HEADER_LOOKAHEAD = 3


def _is_quote_start(lines: list[str], index: int) -> bool:
    """True if ``lines[index]`` begins the quoted chain."""
    line = lines[index]

    if line.lstrip().startswith(">"):
        return True
    if _ORIGINAL_MESSAGE.match(line) or _OUTLOOK_DIVIDER.match(line):
        return True
    if _ON_WROTE.match(line):
        return True
    # A wrapped attribution: "On <date>" here, "... wrote:" a line or two down.
    if _ON_START.match(line):
        for follow in lines[index + 1 : index + 1 + 2]:
            if _WROTE_TAIL.match(follow):
                return True
    if _FROM_HEADER.match(line):
        for follow in lines[index + 1 : index + 1 + _HEADER_LOOKAHEAD]:
            if _FOLLOWING_HEADER.match(follow):
                return True
    return False


def strip_quoted_reply(text: str) -> str:
    """Return only the newly written part of ``text``.

    Falls back to the full text when no quote marker is found, or when cutting
    at the first marker would leave nothing behind.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    for index in range(len(lines)):
        if not _is_quote_start(lines, index):
            continue
        head = "\n".join(lines[:index]).strip()
        # A reply typed *under* the quote, or a bare forward: keep everything.
        return head if head else normalized.strip()

    return normalized.strip()
