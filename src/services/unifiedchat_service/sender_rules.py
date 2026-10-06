"""Carrier rules for which inbound email senders get AI follow-up (ENG-945).

A rule names one address (``dispatch@acme.com``) or one whole domain
(``*@acme.com``). Matching is deliberately literal: ``*@acme.com`` does not
cover ``mail.acme.com`` — a carrier who wants a subdomain names it — so a rule
never reaches further than what the person read back on screen.

``resolve_sender_action`` is the only thing the ingestion path calls. A sender
with no rule gets ``None`` and is handled exactly as before.
"""

from __future__ import annotations

import re
from email.utils import parseaddr

from fleetmule_core.models.uc_inbox_sender_rule import (
    SENDER_PATTERN_MAX_LENGTH,
    SenderRuleAction,
    UcInboxSenderRule,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

DOMAIN_PREFIX = "*@"

# One DNS label: letters, digits and inner hyphens. A domain needs a dot, so
# ``*@localhost`` and a stray word are refused rather than saved as a rule that
# can never match.
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN_RE = re.compile(rf"^{_LABEL}(?:\.{_LABEL})+$")
_LOCAL_RE = re.compile(r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+$")

# Pasted lists arrive comma-, semicolon-, space- or line-separated.
_SPLIT_RE = re.compile(r"[\s,;]+")


class InvalidSenderPattern(ValueError):
    """The text is not an address or a domain a rule can hold."""


def normalize_pattern(raw: str) -> str:
    """Return the stored form of ``raw``, or raise :class:`InvalidSenderPattern`.

    Accepts ``user@host``, ``*@host``, ``@host`` and a bare ``host`` (the last
    two mean the whole domain), with or without ``<angle brackets>`` or quotes,
    in any case.
    """
    value = raw.strip().strip("\"'").strip()
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1].strip()
    value = value.lower()
    if not value:
        raise InvalidSenderPattern("Empty entry")
    if len(value) > SENDER_PATTERN_MAX_LENGTH:
        raise InvalidSenderPattern("Too long")

    if "@" not in value:
        local, domain = "*", value
    else:
        local, _, domain = value.rpartition("@")
        local = local or "*"
    if not _DOMAIN_RE.match(domain):
        raise InvalidSenderPattern("Not a valid email address or domain")
    if local == "*":
        return f"{DOMAIN_PREFIX}{domain}"
    if len(local) > 64 or not _LOCAL_RE.match(local) or ".." in local:
        raise InvalidSenderPattern("Not a valid email address or domain")
    return f"{local}@{domain}"


def split_entries(text: str) -> list[str]:
    """Break a pasted block into its entries, keeping first-seen order."""
    seen: dict[str, None] = {}
    for part in _SPLIT_RE.split(text):
        if part:
            seen.setdefault(part, None)
    return list(seen)


def _sender_address(from_address: str) -> str:
    """The bare lowercase address in a ``From`` value (``Name <a@b.com>`` ok)."""
    return (parseaddr(from_address)[1] or from_address).strip().lower()


def match_sender(
    rules: list[UcInboxSenderRule], from_address: str
) -> UcInboxSenderRule | None:
    """The rule that decides ``from_address``: its own address, else its domain.

    An exact address is more specific than its domain, so
    ``allow dispatch@acme.com`` survives ``block *@acme.com``. Patterns are
    unique per carrier, so there is never a tie to break.
    """
    address = _sender_address(from_address)
    if "@" not in address:
        return None
    domain_pattern = f"{DOMAIN_PREFIX}{address.rpartition('@')[2]}"
    by_pattern = {rule.pattern: rule for rule in rules}
    return by_pattern.get(address) or by_pattern.get(domain_pattern)


async def resolve_sender_action(
    db: AsyncSession, carrier_id: int | None, from_address: str
) -> SenderRuleAction | None:
    """What the carrier's rules say to do with mail from ``from_address``.

    ``None`` when no rule applies — and always for a carrier-less inbox, since
    the platform mailbox has no carrier whose rules could speak for it.
    """
    if carrier_id is None:
        return None
    address = _sender_address(from_address)
    if "@" not in address:
        return None
    result = await db.exec(
        select(UcInboxSenderRule).where(
            UcInboxSenderRule.carrier_id == carrier_id,
            UcInboxSenderRule.pattern.in_(
                [address, f"{DOMAIN_PREFIX}{address.rpartition('@')[2]}"]
            ),
        )
    )
    rule = match_sender(list(result.all()), address)
    return SenderRuleAction(rule.action) if rule else None
