"""Single source of truth for ``ScheduledTask`` schedule semantics.

Four schedule types are supported (see
:class:`fleetmule_core.models.scheduled_task.ScheduleType`):

``interval``  every ``interval_minutes`` minutes. Measured from the moment the
              next run is computed when a schedule is written, and from the
              occurrence being dispatched (``anchor``) by the poller, so a
              task keeps its phase however late a pass picks it up.
``daily``     every day at ``run_at_time`` wall-clock time in ``timezone``.
``weekly``    at ``run_at_time`` on each weekday listed in ``days_of_week``.
``once``      a single run at ``run_once_at``; the caller marks the task
              ``completed`` once that run has been dispatched.

Two task types do not use those columns at all — ``event_agent`` and
``compliance_reminder``, which core groups as ``SCHEDULED_BY_CONFIG``. Their
cadence comes from ``config``, and :func:`compute_next_run` answers for them
*before* it looks at ``schedule_type``, because the value that column carries
for them is the enum's default and means nothing. They are named individually
here rather than read from that set; see the note above its two constants.

This module deliberately lives in ``src/services`` rather than next to either
consumer: both the ``scheduled-tasks`` REST endpoints (``src/api/v1/endpoints``)
and the Celery Beat poller (``src/workers/tasks``) need identical next-run
arithmetic, and a drift between those two siblings would silently double-fire
or skip automations.

Everything here is pure (no DB, no clock beyond an injectable ``now``) so it
can be unit-tested directly.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fleetmule_core.models.scheduled_task import ScheduledTaskType, ScheduleType

#: ``ScheduledTaskType.compliance_reminder`` if this deploy's ``fleetmule-core``
#: has it, and the rescheduling helper if that release is installed at all.
#:
#: Both arrive in a core release later than the pin this repo declares, and this
#: module sits on the start-up import chain — the endpoints and the Celery
#: scheduler both reach it — so a bare ``from fleetmule_core...`` here is not a
#: skipped feature, it is a process that will not boot. ``getattr`` never
#: equals a real ``task_type`` and the guarded import leaves ``None``, so at the
#: old pin the branch below is simply unreachable and this function answers
#: exactly as it did before the change. There are no reminder rows to schedule
#: then either: core has no type for them, so nothing seeds one.
#:
#: ``SCHEDULED_BY_CONFIG`` is deliberately *not* imported. It is a name in an
#: existing module rather than a module of its own, so reaching for it early is
#: an ``ImportError`` that no ``ModuleNotFoundError`` guard catches — see
#: ``tests/unit/test_src_imports_at_the_pin.py``. Adopt it once the pin moves.
_COMPLIANCE_REMINDER_TYPE = getattr(ScheduledTaskType, "compliance_reminder", None)
_EVENT_AGENT_TYPE = getattr(ScheduledTaskType, "event_agent", None)

try:
    from fleetmule_core.services.compliance_reminder_catalog import next_run_for
except ModuleNotFoundError:  # pragma: no cover — the pin window
    next_run_for = None

__all__ = [
    "DEFAULT_TIMEZONE",
    "WEEKDAY_LABELS",
    "ScheduleValidationError",
    "clear_unused_schedule_fields",
    "compute_next_run",
    "describe_schedule",
    "parse_run_at_time",
    "resolve_zone",
    "validate_schedule",
]

DEFAULT_TIMEZONE = "UTC"

# 0=Monday … 6=Sunday, matching datetime.weekday(). This ordering is part of
# the public API contract (schema descriptions + Molly's prompt reference it).
WEEKDAY_LABELS: tuple[str, ...] = (
    "Mon",
    "Tue",
    "Wed",
    "Thu",
    "Fri",
    "Sat",
    "Sun",
)

_RUN_AT_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

_SCHEDULE_TYPE_VALUES = {t.value for t in ScheduleType}


class ScheduleValidationError(ValueError):
    """Raised when a schedule field combination is invalid.

    Callers in the API layer translate this into a 422 response; the message
    is written to be safe to surface to end users and to AI agents.
    """


# ---------------------------------------------------------------------------
# Parsing / coercion helpers
# ---------------------------------------------------------------------------


def resolve_zone(timezone_name: str | None) -> tzinfo:
    """Return the ``tzinfo`` for an IANA zone name, defaulting to UTC.

    An unknown zone falls back to UTC rather than raising — a stored row must
    never be able to wedge the scheduler. :func:`validate_schedule` rejects
    unknown zones at write time, which is where the user gets told.
    """
    if not timezone_name or timezone_name == "UTC":
        return UTC
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        return UTC


def parse_run_at_time(run_at_time: str | None) -> tuple[int, int]:
    """Parse ``"HH:MM"`` into ``(hour, minute)``; midnight when unparseable."""
    if not isinstance(run_at_time, str):
        return (0, 0)
    match = _RUN_AT_TIME_RE.match(run_at_time.strip())
    if match is None:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _as_utc(value: datetime) -> datetime:
    """Coerce a datetime to UTC, treating naive input as already-UTC.

    SQLite (used by the test suite) hands back naive datetimes even for
    ``DateTime(timezone=True)`` columns, so this normalisation is load-bearing.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _normalize_schedule_type(value: Any) -> ScheduleType:
    """Best-effort coercion of a stored/incoming value to ``ScheduleType``.

    Anything unrecognised (including ``None`` on rows written before the
    column existed) degrades to ``interval``, which is the behaviour those
    rows already had.
    """
    raw = getattr(value, "value", value)
    if isinstance(raw, str) and raw in _SCHEDULE_TYPE_VALUES:
        return ScheduleType(raw)
    return ScheduleType.interval


def _normalize_days_of_week(value: Any) -> list[int]:
    """Coerce ``days_of_week`` to a sorted, de-duplicated list of 0–6 ints."""
    if not isinstance(value, (list, tuple, set)):
        return []
    days: set[int] = set()
    for item in value:
        try:
            day = int(item)
        except (TypeError, ValueError):
            continue
        if 0 <= day <= 6:
            days.add(day)
    return sorted(days)


# ---------------------------------------------------------------------------
# Next-run computation
# ---------------------------------------------------------------------------


def compute_next_run(
    task: Any, *, now: datetime | None = None, anchor: datetime | None = None
) -> datetime | None:
    """Return the next UTC instant *task* should run, or ``None`` if never again.

    *anchor* is the occurrence being dispatched, which only the poller has. An
    interval schedule then steps from it by whole intervals to the first slot
    after *now*, instead of starting a fresh interval at *now*: a catch-up
    after downtime would otherwise move every overdue task onto the minute it
    was caught up, undoing the phase spreading the system-task seeders apply.

    ``None`` means the schedule is exhausted — currently only for
    ``schedule_type=once`` whose ``run_once_at`` has already passed (or is
    unset). The caller is responsible for the resulting bookkeeping (clearing
    ``next_run_at`` and marking the task ``completed``).

    Accepts any object exposing the ``ScheduledTask`` schedule attributes so
    the API layer can price a not-yet-persisted schedule.
    """
    now = _as_utc(now) if now is not None else datetime.now(UTC)

    task_type = getattr(task, "task_type", None)
    if task_type is not None and task_type in (
        _COMPLIANCE_REMINDER_TYPE,
        _EVENT_AGENT_TYPE,
    ):
        # These rows carry ``schedule_type=interval`` with no
        # ``interval_minutes``, which every branch below reads as "the schedule
        # is spent" and answers ``None``. The scheduler acts on that by marking
        # the task ``completed``, so falling through would retire a compliance
        # reminder after its first send and unsubscribe an event trigger the
        # first time anything asked what it was due for.
        if task_type == _COMPLIANCE_REMINDER_TYPE and next_run_for is not None:
            return next_run_for(task, now=now)
        # An event trigger is woken by a domain event, never by the clock, and
        # ``next_run_at`` staying NULL is what keeps it out of ``poll_due_tasks``.
        return None

    schedule_type = _normalize_schedule_type(getattr(task, "schedule_type", None))

    if schedule_type is ScheduleType.once:
        run_once_at = getattr(task, "run_once_at", None)
        if not isinstance(run_once_at, datetime):
            return None
        run_once_at = _as_utc(run_once_at)
        return run_once_at if run_once_at > now else None

    if schedule_type is ScheduleType.interval:
        interval_minutes = getattr(task, "interval_minutes", None)
        if not isinstance(interval_minutes, int) or interval_minutes <= 0:
            return None
        step = timedelta(minutes=interval_minutes)
        if anchor is None:
            return now + step
        anchor = _as_utc(anchor)
        missed = max(0, (now - anchor) // step)
        return anchor + (missed + 1) * step

    # daily / weekly — wall-clock time in the task's own zone.
    zone = resolve_zone(getattr(task, "timezone", None))
    hour, minute = parse_run_at_time(getattr(task, "run_at_time", None))

    if schedule_type is ScheduleType.weekly:
        allowed_days = _normalize_days_of_week(getattr(task, "days_of_week", None))
        if not allowed_days:
            return None
    else:
        allowed_days = list(range(7))

    local_today: date = now.astimezone(zone).date()
    # 8 days covers "later today" plus a full week, so a weekly schedule with a
    # single selected weekday always finds its slot.
    for offset in range(8):
        candidate_date = local_today + timedelta(days=offset)
        if candidate_date.weekday() not in allowed_days:
            continue
        candidate = datetime.combine(
            candidate_date, time(hour, minute), tzinfo=zone
        ).astimezone(UTC)
        if candidate > now:
            return candidate
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_schedule(
    *,
    schedule_type: Any,
    interval_minutes: Any = None,
    run_at_time: Any = None,
    days_of_week: Any = None,
    timezone: Any = None,
    run_once_at: Any = None,
    now: datetime | None = None,
) -> None:
    """Validate an *effective* schedule field set, raising on any problem.

    "Effective" means: for a partial update, merge the incoming fields over
    the stored ones before calling this — the rules are about the schedule as
    a whole, not about which fields happened to be sent.

    :raises ScheduleValidationError: with an end-user-safe message.
    """
    raw_type = getattr(schedule_type, "value", schedule_type)
    if raw_type is not None and raw_type not in _SCHEDULE_TYPE_VALUES:
        raise ScheduleValidationError(
            "schedule_type must be one of: " + ", ".join(sorted(_SCHEDULE_TYPE_VALUES))
        )
    resolved = _normalize_schedule_type(schedule_type)

    if timezone is not None:
        if not isinstance(timezone, str) or not timezone.strip():
            raise ScheduleValidationError(
                "timezone must be an IANA zone name such as 'America/Chicago'"
            )
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ScheduleValidationError(
                f"'{timezone}' is not a recognised IANA timezone name "
                "(expected e.g. 'America/Chicago' or 'UTC')"
            ) from exc

    if resolved is ScheduleType.interval:
        if not isinstance(interval_minutes, int) or isinstance(interval_minutes, bool):
            raise ScheduleValidationError(
                "interval_minutes is required when schedule_type=interval"
            )
        if interval_minutes <= 0:
            raise ScheduleValidationError("interval_minutes must be greater than 0")
        return

    if resolved is ScheduleType.once:
        if not isinstance(run_once_at, datetime):
            raise ScheduleValidationError(
                "run_once_at is required when schedule_type=once"
            )
        reference = _as_utc(now) if now is not None else datetime.now(UTC)
        if _as_utc(run_once_at) <= reference:
            raise ScheduleValidationError("run_once_at must be in the future")
        return

    # daily / weekly
    if (
        not isinstance(run_at_time, str)
        or _RUN_AT_TIME_RE.match(run_at_time.strip()) is None
    ):
        raise ScheduleValidationError(
            f"run_at_time is required when schedule_type={resolved.value} and "
            "must be a 24-hour 'HH:MM' string (e.g. '06:30', '18:00')"
        )

    if resolved is ScheduleType.weekly:
        if not isinstance(days_of_week, (list, tuple)) or not days_of_week:
            raise ScheduleValidationError(
                "days_of_week is required when schedule_type=weekly and must "
                "contain at least one weekday (0=Monday … 6=Sunday)"
            )
        for item in days_of_week:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ScheduleValidationError(
                    "days_of_week must contain integers 0–6 (0=Monday … 6=Sunday)"
                )
            if not 0 <= item <= 6:
                raise ScheduleValidationError(
                    "days_of_week values must be between 0 (Monday) and 6 (Sunday)"
                )


# ---------------------------------------------------------------------------
# Normalisation + human-readable summary
# ---------------------------------------------------------------------------


def clear_unused_schedule_fields(task: Any) -> None:
    """Null out the schedule fields that *task*'s ``schedule_type`` ignores.

    Called on create and whenever ``schedule_type`` changes, so a task never
    carries stale leftovers from a different schedule shape (which would show
    up in API reads and confuse both the UI and Molly).
    """
    resolved = _normalize_schedule_type(getattr(task, "schedule_type", None))
    unused: tuple[str, ...]
    if resolved is ScheduleType.interval:
        unused = ("run_at_time", "days_of_week", "run_once_at")
    elif resolved is ScheduleType.daily:
        unused = ("interval_minutes", "days_of_week", "run_once_at")
    elif resolved is ScheduleType.weekly:
        unused = ("interval_minutes", "run_once_at")
    else:  # once
        unused = ("interval_minutes", "run_at_time", "days_of_week")
    for field in unused:
        setattr(task, field, None)

    if resolved is ScheduleType.weekly:
        task.days_of_week = _normalize_days_of_week(getattr(task, "days_of_week", None))


def _format_interval_minutes(minutes: int) -> str:
    days, remainder = divmod(minutes, 1440)
    hours, mins = divmod(remainder, 60)
    parts = [
        f"{value}{unit}"
        for value, unit in ((days, "d"), (hours, "h"), (mins, "m"))
        if value
    ]
    return " ".join(parts) or "0m"


def describe_schedule(task: Any) -> str:
    """One-line, human-readable summary of *task*'s schedule.

    Surfaced as ``schedule_summary`` on API reads so clients (and Molly) get
    the whole schedule as a single string instead of reassembling five fields.
    """
    schedule_type = _normalize_schedule_type(getattr(task, "schedule_type", None))
    zone_name = getattr(task, "timezone", None) or DEFAULT_TIMEZONE

    if schedule_type is ScheduleType.interval:
        interval_minutes = getattr(task, "interval_minutes", None)
        if not isinstance(interval_minutes, int) or interval_minutes <= 0:
            return "No interval configured"
        return f"Every {_format_interval_minutes(interval_minutes)}"

    if schedule_type is ScheduleType.once:
        run_once_at = getattr(task, "run_once_at", None)
        if not isinstance(run_once_at, datetime):
            return "One-time (no run time set)"
        stamp = _as_utc(run_once_at).strftime("%Y-%m-%d %H:%M")
        return f"Once at {stamp} UTC"

    hour, minute = parse_run_at_time(getattr(task, "run_at_time", None))
    at = f"{hour:02d}:{minute:02d}"

    if schedule_type is ScheduleType.daily:
        return f"Daily at {at} ({zone_name})"

    days = _normalize_days_of_week(getattr(task, "days_of_week", None))
    if not days:
        return f"Weekly at {at} ({zone_name}) — no weekdays selected"
    if len(days) == 7:
        labels = "every day"
    else:
        labels = ", ".join(WEEKDAY_LABELS[day] for day in days)
    return f"Weekly at {at} on {labels} ({zone_name})"
