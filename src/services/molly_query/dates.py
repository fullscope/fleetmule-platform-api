"""Date literals Molly may send: ISO dates or ``today``, ``today+30d``, ``today-90d``."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta

_RELATIVE = re.compile(r"^today(?:([+-])(\d{1,5})d)?$", re.IGNORECASE)

DATE_HINT = "an ISO date (2026-03-31), 'today', 'today+30d' or 'today-90d'"


def parse_date_value(value: object, *, today: date | None = None) -> date | None:
    """Return the day ``value`` names, or ``None`` when it is not a date literal.

    A full ISO datetime is accepted and reduced to its day.
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    match = _RELATIVE.match(text)
    if match:
        base = today or datetime.now(UTC).date()
        sign, days = match.group(1), match.group(2)
        if days is None:
            return base
        delta = timedelta(days=int(days))
        return base + delta if sign == "+" else base - delta
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def is_date_only(value: object) -> bool:
    """True when ``value`` names a day with no time of day."""
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if _RELATIVE.match(text):
        return True
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return len(text) == 10


def parse_datetime_value(value: object) -> datetime | None:
    """A UTC datetime for a full ISO datetime literal, else ``None``."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def start_of_day(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)
