"""Pure rules of personal schedules: the plain-reminder shortcut and the prompt."""

from __future__ import annotations

import pytest
from fleetmule_core.models.scheduled_task import ScheduleType

from src.services.personal_schedule_service import (
    INCOMPLETE_MARKER,
    build_personal_instructions,
    reminder_text,
)


class TestReminderText:
    @pytest.mark.parametrize(
        ("prompt", "expected"),
        [
            ("Remind me to check ENG-1160", "Reminder: check ENG-1160"),
            ("remind me to call Bob.", "Reminder: call Bob"),
            ("Please remind me about the DOT audit", "Reminder: the DOT audit"),
            ("Remind me that rent is due!", "Reminder: rent is due"),
            ("Reminder: renew the IFTA permit", "Reminder: renew the IFTA permit"),
        ],
    )
    def test_plain_once_reminders_are_delivered_as_text(self, prompt, expected):
        assert reminder_text(prompt, ScheduleType.once) == expected

    @pytest.mark.parametrize(
        "prompt",
        [
            "Remind me to review the list of expiring cards and send it",
            "Remind me to check ENG-1160 and summarize it",
            "Send me expiring medical cards for all my companies",
            "Remind me to\ncall Bob",
            "Remind me to " + "x" * 300,
            "",
            None,
        ],
    )
    def test_anything_that_asks_for_work_is_not_a_plain_reminder(self, prompt):
        assert reminder_text(prompt, ScheduleType.once) is None

    @pytest.mark.parametrize("schedule", ["daily", "weekly", "interval"])
    def test_only_a_once_schedule_qualifies(self, schedule):
        assert reminder_text("Remind me to check ENG-1160", schedule) is None

    def test_accepts_the_schedule_type_as_a_plain_string(self):
        assert reminder_text("Remind me to stretch", "once") == "Reminder: stretch"


class TestInstructions:
    def test_lists_the_users_companies_and_the_critical_actions(self):
        text = build_personal_instructions(
            user_name="Ann Lee",
            user_id=5,
            timezone="America/Chicago",
            carriers=[(10, "Acme"), (11, "Bolt")],
        )
        assert "Acme (client_id=10)" in text
        assert "Bolt (client_id=11)" in text
        assert INCOMPLETE_MARKER in text

    def test_user_with_no_company_says_so(self):
        text = build_personal_instructions(
            user_name="Ann", user_id=5, timezone=None, carriers=[]
        )
        assert "no company memberships" in text
        assert "UTC" in text
