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

from datetime import UTC, datetime, timedelta


def as_utc(value: datetime) -> datetime:
    """Return ``value`` tz-aware in UTC; naive input is assumed to be UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


# ---------------------------------------------------------------------------
# StarPoint MVR polling backoff (ticket 5).
#
# Recon §1: most states resolve instantly and a few (LA, PA, OH) are queued,
# so the first two hours carry almost every completion — poll every pass
# there. Past that, hourly is plenty, and past 5 *business* days (weekends
# excluded — a Friday order is not aged out on the following Monday) the
# order is given up on rather than polled forever.
# ---------------------------------------------------------------------------

STARPOINT_MVR_FAST_POLL_WINDOW = timedelta(hours=2)
STARPOINT_MVR_FAST_POLL_INTERVAL = timedelta(minutes=10)
STARPOINT_MVR_HOURLY_POLL_INTERVAL = timedelta(hours=1)
STARPOINT_MVR_MAX_AGE_BUSINESS_DAYS = 5


def _is_business_day(moment: datetime) -> bool:
    return moment.weekday() < 5  # Monday=0 .. Sunday=6


def add_business_days(start: datetime, business_days: int) -> datetime:
    """Advance *start* by *business_days* business days (Mon-Fri).

    Weekends are skipped entirely rather than counted, and time-of-day is
    preserved. ``add_business_days(friday_9am, 5)`` lands on the *following*
    Friday at 9am, not the Wednesday four calendar days later.
    """
    current = start
    remaining = business_days
    while remaining > 0:
        current += timedelta(days=1)
        if _is_business_day(current):
            remaining -= 1
    return current


def is_starpoint_mvr_aged_out(ordered_at: datetime, now: datetime) -> bool:
    """True once *now* is at/after ``STARPOINT_MVR_MAX_AGE_BUSINESS_DAYS``
    business days from *ordered_at*."""
    deadline = add_business_days(
        as_utc(ordered_at), STARPOINT_MVR_MAX_AGE_BUSINESS_DAYS
    )
    return as_utc(now) >= deadline


def starpoint_mvr_poll_interval(ordered_at: datetime, now: datetime) -> timedelta:
    """How often a StarPoint MVR order this age should be polled.

    Callers must check :func:`is_starpoint_mvr_aged_out` first — past the
    age-out ceiling this still returns the hourly interval rather than
    raising, since it answers "how often" and not "whether".
    """
    age = as_utc(now) - as_utc(ordered_at)
    if age < STARPOINT_MVR_FAST_POLL_WINDOW:
        return STARPOINT_MVR_FAST_POLL_INTERVAL
    return STARPOINT_MVR_HOURLY_POLL_INTERVAL


def starpoint_mvr_next_poll_at(
    *, ordered_at: datetime, last_polled_at: datetime | None, now: datetime
) -> datetime:
    """When a StarPoint MVR order should next be polled.

    ``last_polled_at=None`` (never polled this run, or the bookkeeping
    lapsed) is due immediately — the base is then *ordered_at* itself. This
    is what keeps the hourly tier from re-polling the same order on all six
    ten-minute beat passes of an hour: each pass compares ``now`` against
    this value instead of re-deriving "which tier am I in" alone, which
    would say yes on every pass regardless of when the order was last
    actually polled.
    """
    if last_polled_at is None:
        return as_utc(ordered_at)
    return as_utc(last_polled_at) + starpoint_mvr_poll_interval(ordered_at, now)
