"""Shared helper: normalise a ``DateTime(timezone=True)`` column read back
from the database.

Postgres round-trips these columns tz-aware, so in production the value is
already correct. SQLite — the test suite's database — does not preserve
tz-awareness and hands back a naive datetime, which raises ``TypeError`` the
moment it is compared against ``datetime.now(UTC)``.

Every ``CarrierIntegration.last_sync_at`` is written as UTC, so treating a
naive value as UTC is lossless. The poll tasks each used to carry their own
copy of this two-line guard, which is how one of them ended up without it.
"""

from __future__ import annotations

from datetime import UTC, datetime


def as_utc(value: datetime) -> datetime:
    """Return ``value`` tz-aware in UTC; naive input is assumed to be UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value
