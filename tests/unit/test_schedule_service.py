"""Unit tests for ``src.services.schedule_service``.

The module is pure (no DB, injectable clock), so these are plain sync tests
built on a lightweight stand-in for a ``ScheduledTask`` row.

Reference clock: 2026-07-30 12:00 UTC, a **Thursday** (weekday() == 3).
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fleetmule_core.models.scheduled_task import ScheduleType

from src.services.schedule_service import (
    ScheduleValidationError,
    clear_unused_schedule_fields,
    compute_next_run,
    describe_schedule,
    parse_run_at_time,
    resolve_zone,
    validate_schedule,
)

NOW = datetime(2026, 7, 30, 12, 0, tzinfo=UTC)  # Thursday


def _task(**overrides):
    """A ScheduledTask-shaped object with every schedule attribute present."""
    fields = {
        "schedule_type": ScheduleType.interval,
        "interval_minutes": None,
        "run_at_time": None,
        "days_of_week": None,
        "timezone": None,
        "run_once_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


# ---------------------------------------------------------------------------
# Interval
# ---------------------------------------------------------------------------


class TestIntervalSchedule:
    def test_next_run_is_now_plus_interval(self):
        task = _task(schedule_type=ScheduleType.interval, interval_minutes=90)
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 30, 13, 30, tzinfo=UTC
        )

    def test_missing_interval_returns_none(self):
        assert compute_next_run(_task(interval_minutes=None), now=NOW) is None

    def test_non_positive_interval_returns_none(self):
        assert compute_next_run(_task(interval_minutes=0), now=NOW) is None

    def test_unknown_schedule_type_degrades_to_interval(self):
        """Rows predating the column (schedule_type NULL) keep interval behaviour."""
        task = _task(schedule_type=None, interval_minutes=60)
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 30, 13, 0, tzinfo=UTC
        )

    def test_summary(self):
        task = _task(interval_minutes=1500)
        assert describe_schedule(task) == "Every 1d 1h"


class TestIntervalAnchoredOnTheDispatchedOccurrence:
    """The poller passes the occurrence it is dispatching as ``anchor``."""

    def test_a_late_pass_keeps_the_task_s_phase(self):
        # Due at 11:57, picked up at 12:00: next is 17:57, not 18:00.
        task = _task(interval_minutes=360)
        anchor = datetime(2026, 7, 30, 11, 57, tzinfo=UTC)
        assert compute_next_run(task, now=NOW, anchor=anchor) == datetime(
            2026, 7, 30, 17, 57, tzinfo=UTC
        )

    def test_missed_occurrences_are_skipped_in_whole_intervals(self):
        # Overdue by 13h after downtime: the 21:00 and 03:00 slots are gone,
        # the next is 09:00 + 3 * 6h = 15:00 — still on the task's own phase.
        task = _task(interval_minutes=360)
        anchor = datetime(2026, 7, 29, 23, 0, tzinfo=UTC)
        assert compute_next_run(task, now=NOW, anchor=anchor) == datetime(
            2026, 7, 30, 17, 0, tzinfo=UTC
        )

    def test_overdue_tasks_keep_distinct_phases(self):
        """Caught up in one pass, two tasks with different phases do not land
        on the same minute."""
        task = _task(interval_minutes=360)
        a = compute_next_run(
            task, now=NOW, anchor=datetime(2026, 7, 29, 20, 5, tzinfo=UTC)
        )
        b = compute_next_run(
            task, now=NOW, anchor=datetime(2026, 7, 29, 21, 40, tzinfo=UTC)
        )
        assert (a, b) == (
            datetime(2026, 7, 30, 14, 5, tzinfo=UTC),
            datetime(2026, 7, 30, 15, 40, tzinfo=UTC),
        )

    def test_an_anchor_exactly_one_interval_ago_moves_a_whole_interval(self):
        task = _task(interval_minutes=60)
        anchor = datetime(2026, 7, 30, 11, 0, tzinfo=UTC)
        assert compute_next_run(task, now=NOW, anchor=anchor) == datetime(
            2026, 7, 30, 13, 0, tzinfo=UTC
        )

    def test_a_naive_anchor_is_read_as_utc(self):
        """SQLite hands the stored instant back without its offset."""
        task = _task(interval_minutes=360)
        anchor = datetime(2026, 7, 30, 11, 57)
        assert compute_next_run(task, now=NOW, anchor=anchor) == datetime(
            2026, 7, 30, 17, 57, tzinfo=UTC
        )

    def test_wall_clock_schedules_ignore_the_anchor(self):
        task = _task(schedule_type=ScheduleType.daily, run_at_time="18:00")
        anchor = datetime(2026, 7, 29, 18, 0, tzinfo=UTC)
        assert compute_next_run(task, now=NOW, anchor=anchor) == datetime(
            2026, 7, 30, 18, 0, tzinfo=UTC
        )


# ---------------------------------------------------------------------------
# Daily
# ---------------------------------------------------------------------------


class TestDailySchedule:
    def test_later_today_in_utc(self):
        task = _task(schedule_type=ScheduleType.daily, run_at_time="18:00")
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 30, 18, 0, tzinfo=UTC
        )

    def test_already_passed_today_rolls_to_tomorrow(self):
        task = _task(schedule_type=ScheduleType.daily, run_at_time="06:00")
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 31, 6, 0, tzinfo=UTC
        )

    def test_wall_clock_time_is_resolved_in_task_timezone(self):
        """06:30 America/Chicago (CDT, UTC-5) is 11:30 UTC — not 06:30 UTC."""
        task = _task(
            schedule_type=ScheduleType.daily,
            run_at_time="06:30",
            timezone="America/Chicago",
        )
        result = compute_next_run(task, now=datetime(2026, 7, 30, 4, 0, tzinfo=UTC))
        assert result == datetime(2026, 7, 30, 11, 30, tzinfo=UTC)

    def test_local_date_rollover_uses_local_day_not_utc_day(self):
        """At 02:00 UTC it is still the previous evening in Chicago."""
        task = _task(
            schedule_type=ScheduleType.daily,
            run_at_time="23:00",
            timezone="America/Chicago",
        )
        # 2026-07-31 02:00 UTC == 2026-07-30 21:00 CDT, so 23:00 CDT is later
        # the same local day → 2026-07-31 04:00 UTC.
        result = compute_next_run(task, now=datetime(2026, 7, 31, 2, 0, tzinfo=UTC))
        assert result == datetime(2026, 7, 31, 4, 0, tzinfo=UTC)

    def test_result_is_strictly_in_the_future(self):
        """A run exactly at *now* must roll forward, never re-fire immediately."""
        task = _task(schedule_type=ScheduleType.daily, run_at_time="12:00")
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 31, 12, 0, tzinfo=UTC
        )

    def test_summary(self):
        task = _task(
            schedule_type=ScheduleType.daily,
            run_at_time="06:30",
            timezone="America/Chicago",
        )
        assert describe_schedule(task) == "Daily at 06:30 (America/Chicago)"


# ---------------------------------------------------------------------------
# Weekly
# ---------------------------------------------------------------------------


class TestWeeklySchedule:
    def test_picks_next_selected_weekday(self):
        """Thursday noon, schedule Mon+Fri 09:00 → Friday."""
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=[0, 4],
        )
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 31, 9, 0, tzinfo=UTC
        )

    def test_wraps_to_next_week(self):
        """Thursday noon, schedule Monday only → the following Monday."""
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=[0],
        )
        assert compute_next_run(task, now=NOW) == datetime(2026, 8, 3, 9, 0, tzinfo=UTC)

    def test_today_still_counts_when_time_has_not_passed(self):
        """Thursday is selected and 18:00 has not happened yet."""
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="18:00",
            days_of_week=[3],
        )
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 30, 18, 0, tzinfo=UTC
        )

    def test_today_selected_but_time_passed_wraps_a_full_week(self):
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="06:00",
            days_of_week=[3],
        )
        assert compute_next_run(task, now=NOW) == datetime(2026, 8, 6, 6, 0, tzinfo=UTC)

    def test_no_weekdays_selected_returns_none(self):
        task = _task(
            schedule_type=ScheduleType.weekly, run_at_time="09:00", days_of_week=[]
        )
        assert compute_next_run(task, now=NOW) is None

    def test_out_of_range_weekdays_are_ignored(self):
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=[4, 99, -1],
        )
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 7, 31, 9, 0, tzinfo=UTC
        )

    def test_summary_lists_selected_days(self):
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=[4, 0],
            timezone="America/Chicago",
        )
        assert (
            describe_schedule(task) == "Weekly at 09:00 on Mon, Fri (America/Chicago)"
        )

    def test_summary_collapses_all_seven_days(self):
        task = _task(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=list(range(7)),
        )
        assert describe_schedule(task) == "Weekly at 09:00 on every day (UTC)"


# ---------------------------------------------------------------------------
# Once
# ---------------------------------------------------------------------------


class TestOnceSchedule:
    def test_future_instant_is_returned_verbatim(self):
        when = datetime(2026, 8, 14, 18, 30, tzinfo=UTC)
        task = _task(schedule_type=ScheduleType.once, run_once_at=when)
        assert compute_next_run(task, now=NOW) == when

    def test_past_instant_returns_none(self):
        task = _task(
            schedule_type=ScheduleType.once,
            run_once_at=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
        )
        assert compute_next_run(task, now=NOW) is None

    def test_missing_instant_returns_none(self):
        assert compute_next_run(_task(schedule_type=ScheduleType.once), now=NOW) is None

    def test_naive_stored_datetime_is_read_as_utc(self):
        """SQLite hands back naive datetimes even for tz-aware columns."""
        task = _task(
            schedule_type=ScheduleType.once,
            run_once_at=datetime(2026, 8, 14, 18, 30),
        )
        assert compute_next_run(task, now=NOW) == datetime(
            2026, 8, 14, 18, 30, tzinfo=UTC
        )

    def test_summary(self):
        task = _task(
            schedule_type=ScheduleType.once,
            run_once_at=datetime(2026, 8, 14, 18, 30, tzinfo=UTC),
        )
        assert describe_schedule(task) == "Once at 2026-08-14 18:30 UTC"


# ---------------------------------------------------------------------------
# validate_schedule
# ---------------------------------------------------------------------------


class TestValidateSchedule:
    def test_interval_requires_interval_minutes(self):
        with pytest.raises(
            ScheduleValidationError, match="interval_minutes is required"
        ):
            validate_schedule(schedule_type=ScheduleType.interval)

    def test_interval_rejects_non_positive(self):
        with pytest.raises(ScheduleValidationError, match="greater than 0"):
            validate_schedule(schedule_type=ScheduleType.interval, interval_minutes=0)

    def test_interval_accepts_positive(self):
        validate_schedule(schedule_type=ScheduleType.interval, interval_minutes=30)

    def test_unknown_schedule_type_rejected(self):
        with pytest.raises(ScheduleValidationError, match="schedule_type must be"):
            validate_schedule(schedule_type="hourly")

    @pytest.mark.parametrize("bad_time", [None, "", "6:30", "25:00", "12:60", "0630"])
    def test_daily_rejects_bad_run_at_time(self, bad_time):
        with pytest.raises(ScheduleValidationError, match="run_at_time is required"):
            validate_schedule(schedule_type=ScheduleType.daily, run_at_time=bad_time)

    def test_daily_accepts_valid_time(self):
        validate_schedule(schedule_type=ScheduleType.daily, run_at_time="00:00")
        validate_schedule(schedule_type=ScheduleType.daily, run_at_time="23:59")

    def test_weekly_requires_days_of_week(self):
        with pytest.raises(ScheduleValidationError, match="days_of_week is required"):
            validate_schedule(
                schedule_type=ScheduleType.weekly,
                run_at_time="09:00",
                days_of_week=[],
            )

    def test_weekly_rejects_out_of_range_day(self):
        with pytest.raises(ScheduleValidationError, match="between 0"):
            validate_schedule(
                schedule_type=ScheduleType.weekly,
                run_at_time="09:00",
                days_of_week=[0, 7],
            )

    def test_weekly_rejects_non_integer_day(self):
        with pytest.raises(ScheduleValidationError, match="integers 0"):
            validate_schedule(
                schedule_type=ScheduleType.weekly,
                run_at_time="09:00",
                days_of_week=["mon"],
            )

    def test_weekly_accepts_valid(self):
        validate_schedule(
            schedule_type=ScheduleType.weekly,
            run_at_time="09:00",
            days_of_week=[0, 6],
        )

    def test_once_requires_run_once_at(self):
        with pytest.raises(ScheduleValidationError, match="run_once_at is required"):
            validate_schedule(schedule_type=ScheduleType.once)

    def test_once_rejects_past_instant(self):
        with pytest.raises(ScheduleValidationError, match="must be in the future"):
            validate_schedule(
                schedule_type=ScheduleType.once,
                run_once_at=datetime(2026, 7, 1, tzinfo=UTC),
                now=NOW,
            )

    def test_once_accepts_future_instant(self):
        validate_schedule(
            schedule_type=ScheduleType.once,
            run_once_at=datetime(2026, 8, 1, tzinfo=UTC),
            now=NOW,
        )

    def test_unknown_timezone_rejected(self):
        with pytest.raises(ScheduleValidationError, match="not a recognised IANA"):
            validate_schedule(
                schedule_type=ScheduleType.daily,
                run_at_time="09:00",
                timezone="Mars/Olympus_Mons",
            )

    def test_known_timezone_accepted(self):
        validate_schedule(
            schedule_type=ScheduleType.daily,
            run_at_time="09:00",
            timezone="America/Chicago",
        )


# ---------------------------------------------------------------------------
# clear_unused_schedule_fields
# ---------------------------------------------------------------------------


class TestClearUnusedScheduleFields:
    def test_interval_clears_wall_clock_and_once_fields(self):
        task = _task(
            schedule_type=ScheduleType.interval,
            interval_minutes=60,
            run_at_time="09:00",
            days_of_week=[1],
            run_once_at=datetime(2026, 8, 1, tzinfo=UTC),
        )
        clear_unused_schedule_fields(task)
        assert task.interval_minutes == 60
        assert task.run_at_time is None
        assert task.days_of_week is None
        assert task.run_once_at is None

    def test_daily_clears_interval_and_weekdays(self):
        task = _task(
            schedule_type=ScheduleType.daily,
            interval_minutes=60,
            run_at_time="09:00",
            days_of_week=[1],
        )
        clear_unused_schedule_fields(task)
        assert task.interval_minutes is None
        assert task.days_of_week is None
        assert task.run_at_time == "09:00"

    def test_weekly_keeps_weekdays_and_normalizes_them(self):
        task = _task(
            schedule_type=ScheduleType.weekly,
            interval_minutes=60,
            run_at_time="09:00",
            days_of_week=[4, 0, 4, 9],
        )
        clear_unused_schedule_fields(task)
        assert task.interval_minutes is None
        assert task.days_of_week == [0, 4]

    def test_once_keeps_only_run_once_at(self):
        when = datetime(2026, 8, 1, tzinfo=UTC)
        task = _task(
            schedule_type=ScheduleType.once,
            interval_minutes=60,
            run_at_time="09:00",
            days_of_week=[1],
            run_once_at=when,
        )
        clear_unused_schedule_fields(task)
        assert task.interval_minutes is None
        assert task.run_at_time is None
        assert task.days_of_week is None
        assert task.run_once_at == when


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("00:00", (0, 0)),
            ("06:30", (6, 30)),
            ("23:59", (23, 59)),
            (" 07:15 ", (7, 15)),
            ("24:00", (0, 0)),
            ("nonsense", (0, 0)),
            (None, (0, 0)),
        ],
    )
    def test_parse_run_at_time(self, raw, expected):
        assert parse_run_at_time(raw) == expected

    def test_resolve_zone_defaults_and_falls_back_to_utc(self):
        assert resolve_zone(None) is UTC
        assert resolve_zone("UTC") is UTC
        assert resolve_zone("Not/AZone") is UTC

    def test_resolve_zone_returns_requested_zone(self):
        zone = resolve_zone("America/Chicago")
        assert str(zone) == "America/Chicago"
